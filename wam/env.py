"""C MuJoCo environment: an xArm 7 pushes an articulated object with links 4-6 while a wrist leveler holds a plate with
a loose cylinder on it level. The policy drives joints 1-4; a damped-least-squares controller drives joints 5-7.

Every reported score comes from this env. Training runs in wam/warp_env.py, which reproduces it in batch.
Reward terms follow REWARD_DESIGN.md; the task set is TASK_SET.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never

import mujoco
import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
Obs = npt.NDArray[np.float32]

ASSETS = Path(__file__).parents[1] / "assets"
FRAME_SKIP = 20  # 1 kHz physics, 50 Hz control
ACTION_SCALE = 0.04  # rad per control step at |a| = 1
# The position target may lead the measured joint by at most this much; otherwise it winds up while a link is blocked.
MAX_LEAD = 0.1  # rad
EPISODE_STEPS = 250

F_MIN, F_MAX = 1.0, 60.0  # N
REACH_SCALE = 0.1  # m
DOOR_RANGE = 1.2  # rad; a task's progress weight is W_PROGRESS * DOOR_RANGE / its range
W_PROGRESS, W_REACH, W_WRONG, W_FORCE = 50.0, 5.0, 0.5, 0.5
W_ENERGY = 0.004  # per W of arm mechanical power (Fu, Cheng, Pathak, CoRL 2022, Table 1)
SUCCESS_BONUS, SPILL_PENALTY = 20.0, 15.0

START_TILT = np.radians(2.0)
SLIDE_ANGLE_RANGE = (np.radians(15.0), np.radians(35.0))  # the tray object's friction angle, drawn per episode
OBJECT_RADIUS, OBJECT_HALF_HEIGHT, OBJECT_MASS = 0.03, 0.02, 0.2  # m, m, kg; slides before it tips
PLATE_RADIUS, PLATE_HALF_THICKNESS = 0.09, 0.004  # must match the plate geom in xarm7_wam.xml
MIN_TRAY_HEIGHT = 0.15  # m; lower, the arm can crush the cylinder into the floor
# Held at reset: the cylinder lands within ~30 ms and the arm's gravity sag settles by ~250 ms (log.md 2026-11-27).
SETTLE_STEPS = 250
# Default CCD tolerance lets the cylinder-plate pair report a spurious 48 mm penetration and eject it (log.md 2026-11-27).
TRAY_CCD_TOLERANCE = 1e-9
MAX_START_TRIES = 1000  # arm draws per fixture pose; some poses admit no valid start
HINGE_FRACTION = 2 / 3  # where along a hinged door the push point sits (0 hinge, 1 free edge)
OCCLUSION = 0.05  # m between links 4-6 and the mover at which a one-look target freezes
OBS_SIZE = 43

# Force columns: door contact by arm group, then arm contact with anything else.
UPPER, LINK4, LINK5, LINK6, EE, SCENE = range(6)
BODY_GROUP = {"link_base": UPPER, "link1": UPPER, "link2": UPPER, "link3": UPPER,
              "link4": LINK4, "link5": LINK5, "link6": LINK6, "link7": EE}
FK_BODIES = ("link4", "link6")
FOREARM = "link5_c2"


@dataclass(frozen=True)
class Fixed:
    """Goal at a fixed joint coordinate. The arm starts on the side of the mover that `outward` (mover frame) points to."""

    value: float
    outward: tuple[float, float, float]


@dataclass(frozen=True)
class Along:
    """Goal drawn lo..hi along the slide axis in direction `sign`, behind a physical stop; the arm starts behind it."""

    lo: float
    hi: float
    sign: float


@dataclass(frozen=True)
class BoxFamily:
    """The box on its rail, redrawn per episode: push azimuth from `arcs` (lo, hi, home yaw), outside `held_out`, and size."""

    arcs: tuple[tuple[float, float, float], ...]
    held_out: tuple[float, float]
    half_xy: tuple[float, float]
    half_z: tuple[float, float]


@dataclass(frozen=True)
class HingeFamily:
    """T0 reflected across the robot's sagittal plane, door resized and the layout turned by beta about the base."""

    half_w: tuple[float, float]
    half_h: tuple[float, float]
    beta: tuple[float, float]


@dataclass(frozen=True)
class Task:
    scene: str
    fixture: str
    mover: str
    joint: str
    start: tuple[float, float]
    goal: Fixed | Along
    range: float
    tol: float
    home_yaw: float = 0.0
    family: BoxFamily | HingeFamily | None = None


TaskName = Literal["T0", "T1", "T2", "T4x", "T4xneg", "F", "H"]
_DOOR = Task("close_cabinet.xml", "cabinet", "door", "door_hinge", (1.0, 1.4), Fixed(0.0, (0, -1, 0)), DOOR_RANGE, 0.05)
_BOX = Task("task_box_x.xml", "fixture", "mover", "slide_x", (0.0, 0.0), Along(0.20, 0.30, 1.0), 0.25, 0.02)
TASKS: dict[TaskName, Task] = {
    "T0": _DOOR,
    "T1": Task("task_slide_door.xml", "fixture", "mover", "slide", (-0.30, -0.20), Fixed(0.0, (-1, 0, 0)), 0.25, 0.015),
    "T2": Task("task_drawer_push.xml", "fixture", "mover", "slide", (0.15, 0.30), Fixed(0.0, (1, 0, 0)), 0.225, 0.015),
    "T4x": _BOX,
    "T4xneg": Task(_BOX.scene, "fixture", "mover", "slide_x", (0.0, 0.0), Along(0.20, 0.30, -1.0), 0.25, 0.02, home_yaw=0.9),
    # Arcs: where a scripted forearm push solves >= 60% of starts (log.md 2026-11-25). The held-out band covers T2's
    # push directions, so T2 is unseen in both object and direction.
    "F": Task(_BOX.scene, "fixture", "mover", "slide_x", (0.0, 0.0), _BOX.goal, 0.25, 0.02, family=BoxFamily(
        arcs=((np.radians(-10), np.radians(110), 0.0), (np.radians(210), np.radians(250), 0.9)),
        held_out=(np.radians(10), np.radians(50)), half_xy=(0.04, 0.07), half_z=(0.10, 0.14))),
    # The arm pushes from +y and T0 itself (unreflected) never appears (log.md 2026-11-28).
    "H": Task("close_cabinet.xml", "cabinet", "door", "door_hinge", (1.0, 1.4), Fixed(0.0, (0, 1, 0)), DOOR_RANGE, 0.05,
              family=HingeFamily(half_w=(0.08, 0.15), half_h=(0.14, 0.22), beta=(np.radians(-25), np.radians(25)))),
}


@dataclass(frozen=True)
class Perfect:
    """The simulator's live contact target."""


@dataclass(frozen=True)
class OneLook:
    """What a camera could give: the target shifted by `offset` and the push direction turned by `yaw_deg` about the
    vertical, frozen once links 4-6 come within OCCLUSION of the mover. The sizes are assumptions, not measurements."""

    offset: Array
    yaw_deg: float


View = Perfect | OneLook


@dataclass(frozen=True)
class Info:
    success: bool
    valid_fraction: float  # share of closing done with links 4-6 pushing and nothing else touching
    spill: bool
    distance_norm: float
    forces: Array  # mean normal force over the step's substeps, columns UPPER..SCENE
    penetration: float


def add_tray_object(spec: mujoco.MjSpec) -> None:
    body = spec.worldbody.add_body(name="tray_object")
    body.add_freejoint()
    body.add_geom(name="tray_object", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[OBJECT_RADIUS, OBJECT_HALF_HEIGHT, 0],
                  mass=OBJECT_MASS, rgba=[0.9, 0.6, 0.1, 1], contype=1, conaffinity=1, condim=3, solref=[0.002, 1],
                  solimp=[0.95, 0.99, 0.001, 0.5, 2],
                  priority=1)  # the contact takes this geom's friction, not the max of both
    # Without noslip and multiccd, soft-contact creep slides the cylinder off at ~60% of its friction angle.
    spec.option.noslip_iterations = 10
    multiccd = getattr(mujoco.mjtEnableBit, "mjENBL_MULTICCD", None)  # MuJoCo < 4; MuJoCo 4 has it on by default
    if multiccd is not None:
        spec.option.enableflags |= multiccd
    else:
        spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    spec.option.ccd_tolerance = TRAY_CCD_TOLERANCE


def _yawed(v: Array, degrees: float) -> Array:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


class Env:
    def __init__(self, task: TaskName) -> None:
        self.name, self.task = task, TASKS[task]
        spec = mujoco.MjSpec.from_file(str(ASSETS / self.task.scene))
        quat = np.array(spec.geom("plate").quat, float)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
        self.plate_mount = rotation.reshape(3, 3)  # the plate in link 7's frame
        add_tray_object(spec)
        m = self.model = spec.compile()
        self.data, self.ik_data, self.const_data = mujoco.MjData(m), mujoco.MjData(m), mujoco.MjData(m)
        self.rng = np.random.default_rng()
        self.view: View = Perfect()
        self.held: tuple[Array, Array] | None = None

        self.home = m.key("home").qpos[:7].copy()
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.link7 = m.body("link7").id
        self.fk_bodies = [m.body(name).id for name in FK_BODIES]
        self.plate_geom, self.object_geom, self.forearm_geom = m.geom("plate").id, m.geom("tray_object").id, m.geom(FOREARM).id
        self.object_qpos = int(m.jnt_qposadr[m.body("tray_object").jntadr[0]])
        self.fixture_body, self.mover_body = m.body(self.task.fixture).id, m.body(self.task.mover).id
        self.fixture_home = m.body_pos[self.fixture_body].copy()
        fq = m.body_quat[self.fixture_body]
        self.fixture_yaw0 = 2.0 * np.arctan2(fq[3], fq[0])  # fixtures are only turned about z
        self.joint = m.joint(self.task.joint).id
        self.qadr, self.vadr = int(m.jnt_qposadr[self.joint]), int(m.jnt_dofadr[self.joint])
        self.hinged = m.jnt_type[self.joint] == mujoco.mjtJoint.mjJNT_HINGE
        self.mover_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.mover_body]
        self.geom_group = np.array([BODY_GROUP.get(m.body(m.geom_bodyid[g]).name, -1) for g in range(m.ngeom)])
        self.distal_geoms = [g for g in range(m.ngeom) if self.geom_group[g] > 0 and m.geom_contype[g]]
        self.capsules = [g for g in range(m.ngeom) if m.geom(g).name.startswith(("link4_c", "link5_c", "link6_c"))]
        match self.task.family:
            case HingeFamily():
                self.family_geoms = [m.geom("door").id, m.geom("carcass").id]
            case BoxFamily():
                self.family_geoms = [m.geom("box").id]
            case None:
                self.family_geoms = []

        self.q_target, self.last_action = self.home.copy(), np.zeros(7)
        self.goal, self.yaw, self.outward = 0.0, 0.0, np.zeros(3)
        self.start_distance = self.link_distance = self.closing = self.valid_closing = 0.0

    # ---------- reset ----------

    def reset(self, seed: int) -> Obs:
        self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        while not self._draw_start():
            pass
        self.q_target = self.data.qpos[:7].copy()
        self.data.ctrl[:] = self.q_target
        self.last_action = np.zeros(7)
        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        self.held = None
        self.start_distance, self.link_distance = self._distance(), self._link_distance()
        self.closing = self.valid_closing = 0.0
        return self._obs()

    def _draw_start(self) -> bool:
        """Draw a fixture pose and goal, then arm starts until one is valid; False if none was found."""
        m, d, rng, task = self.model, self.data, self.rng, self.task
        shift, turn = 0.1, np.radians(20.0)
        self.yaw = rng.uniform(-turn, turn)
        m.geom_friction[self.object_geom, 0] = np.tan(rng.uniform(*SLIDE_ANGLE_RANGE))
        m.body_pos[self.fixture_body] = self.fixture_home + np.append(rng.uniform(-shift, shift, 2), 0.0)
        home, home_yaw = self.home.copy(), task.home_yaw
        match task.family:
            case HingeFamily():
                home = self._draw_hinge_family(task.family)
            case BoxFamily():
                azimuth, home_yaw = self._draw_box_family(task.family)
                self.yaw = azimuth - self.fixture_yaw0
            case None:
                pass
        mujoco.mju_axisAngle2Quat(m.body_quat[self.fixture_body], np.array([0.0, 0.0, 1.0]), self.fixture_yaw0 + self.yaw)
        match task.goal:
            case Fixed(value, outward):
                self.goal, self.outward = value, np.array(outward, float)
            case Along(lo, hi, sign):
                self.goal = sign * rng.uniform(lo, hi)
                self.outward = -(sign * m.jnt_axis[self.joint])
                m.jnt_range[self.joint, int(sign > 0)] = self.goal
            case _:
                assert_never(task.goal)
        lo, hi = task.start
        home[0] += home_yaw
        for _ in range(MAX_START_TRIES):
            d.qpos[self.qadr] = rng.uniform(lo, hi) if hi > lo else lo
            d.qpos[:7] = np.clip(home + rng.uniform(-0.5, 0.5, 7), self.ctrl_lo, self.ctrl_hi)
            self._level(d, 20, self.ctrl_lo[4:], self.ctrl_hi[4:])
            self._place_object()
            mujoco.mj_forward(m, d)
            clear = d.ncon == 0 and d.geom_xpos[self.plate_geom][2] > MIN_TRAY_HEIGHT
            if clear and self.plate_tilt() < START_TILT and self._outside():
                return True
        return False

    def _draw_box_family(self, family: BoxFamily) -> tuple[float, float]:
        rng = self.rng
        while True:
            lo, hi, home_yaw = family.arcs[rng.integers(len(family.arcs))]
            azimuth = rng.uniform(lo, hi)
            if not family.held_out[0] <= (azimuth + np.pi) % (2 * np.pi) - np.pi <= family.held_out[1]:
                break
        half = np.array([*rng.uniform(*family.half_xy, 2), rng.uniform(*family.half_z)])
        self._resize(self.family_geoms[0], half, self.model.geom_pos[self.family_geoms[0]].copy())
        self._refresh_resized()
        return azimuth, home_yaw

    def _draw_hinge_family(self, family: HingeFamily) -> Array:
        """Returns T0's home reflected (joints about z, 1, 3, 5, 7, change sign) with joint 1 turned by beta."""
        m, rng = self.model, self.rng
        w, h, beta = rng.uniform(*family.half_w), rng.uniform(*family.half_h), rng.uniform(*family.beta)
        door, carcass = self.family_geoms
        self._resize(door, np.array([w, 0.009, h]), np.array([w, 0.0, 0.0]))
        self._resize(carcass, np.array([w, 0.15, h]), np.array([w, -0.159, 0.0]))
        m.jnt_axis[self.joint] = (0.0, 0.0, 1.0)
        self._refresh_resized()
        spread = m.body_pos[self.fixture_body][:2] - self.fixture_home[:2]
        x, y = self.fixture_home[0] + spread[0], -(self.fixture_home[1] + spread[1])
        cb, sb = np.cos(beta), np.sin(beta)
        m.body_pos[self.fixture_body][:2] = (cb * x - sb * y, sb * x + cb * y)
        self.yaw = -(self.fixture_yaw0 + self.yaw) - self.fixture_yaw0 + beta
        home = self.home * np.array([-1, 1, -1, 1, -1, 1, -1])
        home[0] += beta
        return home

    def _resize(self, geom: int, half: Array, pos: Array) -> None:
        m = self.model
        m.geom_size[geom], m.geom_pos[geom] = half, pos
        m.geom_rbound[geom] = np.linalg.norm(half)
        m.geom_aabb[geom] = np.concatenate([np.zeros(3), half])

    def _refresh_resized(self) -> None:
        """Update what MuJoCo compiled from the old sizes: the mover's inertia and centre of mass (a uniform box of fixed
        mass), the solver weights, and the collision tree. C MuJoCo culls contacts with the compiled bvh_aabb, so without
        the refit whatever sticks out past the compiled size is not solid (the v2 bug, log.md 2026-11-29)."""
        m, rot = self.model, np.zeros(9)
        geom, body = self.mover_geoms[0], self.mover_body
        half = m.geom_size[geom]
        box = m.body_mass[body] / 3.0 * (np.sum(half ** 2) - half ** 2)
        mujoco.mju_quat2Mat(rot, m.body_iquat[body])  # the compiled iquat permutes the box axes
        m.body_inertia[body] = rot.reshape(3, 3).T ** 2 @ box
        m.body_ipos[body] = m.geom_pos[geom]
        mujoco.mj_setConst(m, self.const_data)
        for b in {int(m.geom_bodyid[g]) for g in self.family_geoms}:
            mujoco.mju_quat2Mat(rot, m.body_iquat[b])
            to_body = rot.reshape(3, 3).T.copy()
            bounds: dict[int, tuple[Array, Array]] = {}
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                mujoco.mju_quat2Mat(rot, m.geom_quat[g])
                r, aabb = rot.reshape(3, 3), m.geom_aabb[g].ravel()
                centre = to_body @ (m.geom_pos[g] + r @ aabb[:3] - m.body_ipos[b])
                extent = np.abs(to_body @ r) @ aabb[3:]
                bounds[g] = (centre - extent, centre + extent)
            for node in range(m.body_bvhadr[b], m.body_bvhadr[b] + m.body_bvhnum[b]):
                inside = [int(m.bvh_nodeid[node])] if m.bvh_nodeid[node] >= 0 else list(bounds)
                low = np.min([bounds[g][0] for g in inside], 0)
                high = np.max([bounds[g][1] for g in inside], 0)
                m.bvh_aabb[node] = np.concatenate([(low + high) / 2, (high - low) / 2])

    def _place_object(self) -> None:
        """Stand the cylinder on the plate's centre, 1 mm clear so the start is out of contact."""
        mujoco.mj_kinematics(self.model, self.data)
        lift = PLATE_HALF_THICKNESS + OBJECT_HALF_HEIGHT + 0.001
        self.data.qpos[self.object_qpos:self.object_qpos + 3] = self.data.geom_xpos[self.plate_geom] + lift * self._plate_up()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self._plate_frame().ravel())
        self.data.qpos[self.object_qpos + 3:self.object_qpos + 7] = quat

    # ---------- step ----------

    def step(self, action: npt.NDArray[np.floating]) -> tuple[Obs, float, bool, Info]:
        d, lo, hi = self.data, self.ctrl_lo, self.ctrl_hi
        action = np.clip(action, -1.0, 1.0)
        q = d.qpos[:7]
        previous = self.q_target
        arm = np.clip(np.clip(previous[:4] + ACTION_SCALE * action, q[:4] - MAX_LEAD, q[:4] + MAX_LEAD), lo[:4], hi[:4])
        self.ik_data.qpos[:] = d.qpos
        self.ik_data.qpos[:4] = arm
        wrist = np.clip(self._level(self.ik_data, 3, q[4:7] - MAX_LEAD, q[4:7] + MAX_LEAD), lo[4:], hi[4:])
        self.last_action = np.concatenate([action, (wrist - previous[4:]) / ACTION_SCALE])
        self.q_target = np.clip(np.concatenate([arm, wrist]), lo, hi)

        distance_before = self._distance()
        forces, penetration = np.zeros(6), 0.0
        for k in range(FRAME_SKIP):  # targets ramp linearly across the substeps
            d.ctrl[:] = previous + (k + 1) / FRAME_SKIP * (self.q_target - previous)
            mujoco.mj_step(self.model, d)
            forces += self._contact_forces()
            if d.ncon:
                penetration = max(penetration, -d.contact.dist.min())
        forces /= FRAME_SKIP

        distance = self._distance()
        closed = distance_before - distance
        allowed, wrong = forces[1:4].sum(), forces[UPPER] + forces[EE] + forces[SCENE]
        valid = allowed > F_MIN and wrong == 0.0
        self.closing += max(closed, 0.0)
        self.valid_closing += valid * max(closed, 0.0)
        link_before, self.link_distance = self.link_distance, self._link_distance()
        reward = (W_PROGRESS * DOOR_RANGE / self.task.range * (valid * max(closed, 0.0) - max(-closed, 0.0))
                  + W_REACH * (np.exp(-self.link_distance / REACH_SCALE) - np.exp(-link_before / REACH_SCALE))
                  - W_WRONG * (wrong > 0.0)
                  - W_FORCE * min(max(allowed + wrong - F_MAX, 0.0) / F_MAX, 1.0)
                  - W_ENERGY * np.sum(np.abs(d.qfrc_actuator[:7] * d.qvel[:7])))
        success, spill = distance < self.task.tol, self.spilled()
        if success:
            reward += SUCCESS_BONUS * min(self.valid_closing / max(self.start_distance - distance, 1e-9), 1.0)
        elif spill:
            reward -= SPILL_PENALTY
        valid_fraction = self.valid_closing / self.closing if self.closing > 1e-6 else 0.0
        info = Info(success, valid_fraction, spill, distance / self.task.range, forces, penetration)
        return self._obs(), float(reward), success or spill, info

    def _level(self, data: mujoco.MjData, iterations: int, lo: Array, hi: Array) -> Array:
        """Damped least squares on joints 5-7 toward a vertical plate normal (link 7's y axis), clamped to lo..hi."""
        jac = np.zeros((3, self.model.nv))
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            normal = data.xmat[self.link7].reshape(3, 3)[:, 1]
            error = np.cross(normal, [0.0, 0.0, np.sign(normal[2])])
            mujoco.mj_jacBody(self.model, data, None, jac, self.link7)
            wrist = jac[:, 4:7]
            step = wrist.T @ np.linalg.solve(wrist @ wrist.T + 1e-4 * np.eye(3), error)
            data.qpos[4:7] = np.clip(data.qpos[4:7] + step, lo, hi)
        return data.qpos[4:7].copy()

    def _contact_forces(self) -> Array:
        forces, wrench = np.zeros(6), np.zeros(6)
        mover = self.mover_geoms
        for i in range(self.data.ncon):
            g1, g2 = self.data.contact[i].geom1, self.data.contact[i].geom2
            if self.object_geom in (g1, g2):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            a1, a2 = self.geom_group[g1], self.geom_group[g2]
            if g1 in mover and a2 >= 0:
                forces[a2] += wrench[0]
            elif g2 in mover and a1 >= 0:
                forces[a1] += wrench[0]
            elif a1 >= 0 or a2 >= 0:
                forces[SCENE] += wrench[0]
        return forces

    # ---------- geometry ----------

    def _distance(self) -> float:
        return float(np.linalg.norm(self.data.qpos[[self.qadr]] - self.goal))

    def _link_distance(self) -> float:
        fromto = np.zeros(6)
        return max(0.0, min(mujoco.mj_geomDistance(self.model, self.data, a, g, 1.0, fromto)
                            for a in self.capsules for g in self.mover_geoms))

    def _plate_frame(self) -> Array:
        """Read from link 7, not the plate geom, whose frame MuJoCo may re-orient."""
        return self.data.xmat[self.link7].reshape(3, 3) @ self.plate_mount

    def _plate_up(self) -> Array:
        axis = self._plate_frame()[:, 2]
        return axis if axis[2] >= 0.0 else -axis

    def plate_tilt(self) -> float:
        return float(np.arccos(np.clip(abs(self.data.xmat[self.link7].reshape(3, 3)[2, 1]), 0.0, 1.0)))

    def spilled(self) -> bool:
        """The cylinder's centre has left the cylinder above the plate."""
        up = self._plate_up()
        offset = self.data.geom_xpos[self.object_geom] - self.data.geom_xpos[self.plate_geom]
        height = offset @ up
        return bool(np.linalg.norm(offset - height * up) > PLATE_RADIUS or not 0.0 < height < 0.1)

    def _outside(self) -> bool:
        """Every distal arm geom is on the push side of the plane through the mover's origin."""
        outward = self.data.xmat[self.mover_body].reshape(3, 3) @ self.outward
        offsets = self.data.geom_xpos[self.distal_geoms] - self.data.xpos[self.mover_body]
        return bool(np.all(offsets @ outward > 0.0))

    def _hinge_point(self) -> Array:
        """HINGE_FRACTION of the way out along the door, on its arm-side face (the push point validated on T0)."""
        door = self.mover_geoms[0]
        half, pos = self.model.geom_size[door], self.model.geom_pos[door]
        along = np.sign(pos[0]) or 1.0  # the door extends along +x or, mirrored, -x from the hinge
        local = pos + np.array([along * (2 * HINGE_FRACTION - 1) * half[0], 0.0, 0.0]) + half[1] * self.outward
        return self.data.xpos[self.mover_body] + self.data.xmat[self.mover_body].reshape(3, 3) @ local

    def contact_target(self) -> tuple[Array, Array]:
        """The surface point to push and the direction it moves toward the goal. Slide: where a ray along the joint
        axis, started 0.4 m behind the mover, first meets it. Hinge: the push point, moving tangent to its arc."""
        toward = self.goal - self.data.qpos[[self.qadr]]
        if self.hinged:
            world = np.cross(self.data.xaxis[self.joint], self._hinge_point() - self.data.xanchor[self.joint])
            world = world * np.sign(toward[0])
        else:
            world = toward[0] * self.data.xaxis[self.joint]
        norm = np.linalg.norm(world)
        direction = world / norm if norm > 1e-9 else np.zeros(3)
        if self.hinged:
            return self._hinge_point(), direction
        start = self.data.xpos[self.mover_body] - 0.4 * direction
        best = np.inf
        for g in self.mover_geoms:
            dist = mujoco.mju_rayGeom(self.data.geom_xpos[g], self.data.geom_xmat[g], self.model.geom_size[g],
                                      start, direction, self.model.geom_type[g])
            if 0 <= dist < best:
                best = dist
        return (start + best * direction if np.isfinite(best) else self.data.xpos[self.mover_body].copy()), direction

    def seen_target(self) -> tuple[Array, Array]:
        """contact_target as the current view reports it."""
        if self.held is not None:
            return self.held
        target, direction = self.contact_target()
        match self.view:
            case Perfect():
                return target, direction
            case OneLook(offset, yaw_deg):
                seen = target + offset, _yawed(direction, yaw_deg)
                if self.link_distance < OCCLUSION:
                    self.held = seen
                return seen
            case _:
                assert_never(self.view)

    def _obs(self) -> Obs:
        """Arm state (28), contact target minus forearm (3), push direction (3), elbow, forearm and wrist positions (9)."""
        d = self.data
        target, direction = self.seen_target()
        forearm = d.geom_xpos[self.forearm_geom]
        return np.concatenate([d.qpos[:7], d.qvel[:7], self.q_target - d.qpos[:7], self.last_action, target - forearm,
                               direction, d.xpos[self.fk_bodies[0]], forearm, d.xpos[self.fk_bodies[1]]]).astype(np.float32)
