# Warp kernels annotate arguments in Warp's own type language, which pyright cannot read.
# pyright: reportInvalidTypeForm=false, reportUntypedFunctionDecorator=false
"""Batched MuJoCo Warp version of wam/env.py for training families F and H (log.md 2026-11-28).

Physics is MuJoCo Warp (MuJoCo >= 4); everything around it is batched torch on zero-copy views of the Warp arrays,
written to match Env step for step. Deliberate differences:
- Starts come from a pool drawn by the C env (`start_pool`), sampled with replacement.
- The reach term's forearm-to-mover distance uses REACH_POINTS points along each link 4-6 capsule against the box.
- The one-look interface draws its bias per episode: offset up to MAX_OFFSET, yaw and pitch up to MAX_ANGLE.
Policies are scored in C MuJoCo, not here (sim-backend decision, log.md 2026-11-27).
"""
from __future__ import annotations

import multiprocessing
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import mujoco
import mujoco_warp as mjw
import numpy as np
import numpy.typing as npt
import torch
import warp as wp
from mujoco_warp._src import collision_convex

from wam.env import (
    ACTION_SCALE,
    DOOR_RANGE,
    EPISODE_STEPS,
    F_MAX,
    F_MIN,
    FRAME_SKIP,
    HINGE_FRACTION,
    MAX_LEAD,
    OCCLUSION,
    PLATE_RADIUS,
    REACH_SCALE,
    SCENE,
    SPILL_PENALTY,
    SUCCESS_BONUS,
    W_ENERGY,
    W_FORCE,
    W_PROGRESS,
    W_REACH,
    W_WRONG,
    Env,
    Fixed,
    TaskName,
)

# Warp's EPA horizon buffer (24 edges) overflows on ~5% of worlds with the cylinder tray contacts and can corrupt contact
# depth. The kernel bounds by the array's size, so allocate it larger.
collision_convex.MJ_MAX_EPAHORIZON = 64
REACH_POINTS = 5
MAX_OFFSET, MAX_ANGLE = 0.03, np.radians(10.0)
Interface = Literal["live", "freeze"]  # biased target; "freeze" also stops updating it at OCCLUSION
BATCHED = ("body_pos", "body_quat", "geom_friction", "geom_size", "geom_pos", "geom_rbound", "geom_aabb", "jnt_axis",
           "body_inertia", "body_ipos", "dof_invweight0", "body_invweight0", "jnt_range")  # per-world model fields
POOL_KEYS = ("qpos", "qvel", "q_target", "goal", "fixture_pos", "fixture_quat", "friction", "geom_size", "geom_pos",
             "geom_rbound", "geom_aabb", "jnt_axis", "body_inertia", "body_ipos", "dof_invweight0", "body_invweight0")
Pool = dict[str, npt.NDArray[np.float64]]


@wp.kernel
def _accumulate_forces(  # noqa: PLR0917, ANN202 (Warp kernel)
    nacon: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=int),
    force: wp.array(dtype=wp.spatial_vector), group: wp.array(dtype=int), mover: wp.array(dtype=int), obj: int,
    out: wp.array2d(dtype=float),
):
    """Env._contact_forces for one substep, every world."""
    i = wp.tid()
    if i >= nacon[0]:
        return
    g1, g2 = geom[i][0], geom[i][1]
    if g1 == obj or g2 == obj:  # noqa: PLR1714 (no tuples in Warp kernels)
        return
    a1, a2 = group[g1], group[g2]
    column = -1
    if mover[g1] == 1 and a2 >= 0:
        column = a2
    elif mover[g2] == 1 and a1 >= 0:
        column = a1
    elif a1 >= 0 or a2 >= 0:
        column = SCENE
    if column >= 0:
        wp.atomic_add(out, worldid[i], column, force[i][0])


@wp.kernel
def _ramp_ctrl(  # noqa: ANN202 (Warp kernel)
    previous: wp.array2d(dtype=float), target: wp.array2d(dtype=float), fraction: float, ctrl: wp.array2d(dtype=float),
):
    w, j = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    ctrl[w, j] = previous[w, j] + fraction * (target[w, j] - previous[w, j])


def _draw_starts(job: tuple[TaskName, npt.NDArray[np.int64]]) -> Pool:
    task, seeds = job
    env = Env(task)
    m, d, g, j, b = env.model, env.data, env.family_geoms, env.joint, env.mover_body
    rows: dict[str, list[npt.NDArray[np.float64]]] = {k: [] for k in POOL_KEYS}
    for seed in seeds:
        env.reset(seed=int(seed))
        for key, value in (("qpos", d.qpos), ("qvel", d.qvel), ("q_target", env.q_target), ("goal", np.array([env.goal])),
                           ("fixture_pos", m.body_pos[env.fixture_body]), ("fixture_quat", m.body_quat[env.fixture_body]),
                           ("friction", m.geom_friction[env.object_geom]), ("geom_size", m.geom_size[g]),
                           ("geom_pos", m.geom_pos[g]), ("geom_rbound", m.geom_rbound[g]),
                           ("geom_aabb", m.geom_aabb[g].reshape(-1, 2, 3)), ("jnt_axis", m.jnt_axis[j]),
                           ("body_inertia", m.body_inertia[b]), ("body_ipos", m.body_ipos[b]),
                           ("dof_invweight0", m.dof_invweight0[env.vadr]), ("body_invweight0", m.body_invweight0[b])):
            rows[key].append(np.array(value, copy=True))
    return {k: np.array(v) for k, v in rows.items()}


def start_pool(n: int, seed: int, task: TaskName, path: Path | None = None, workers: int = 1) -> Pool:
    """n starts drawn by the C env, start i with reset seed `seed + i`: the state after reset and the per-episode model
    values. Split over `workers` processes with the same result. Cached at `path`."""
    if path is not None and path.exists():
        return dict(np.load(path))
    chunks = np.array_split(np.arange(seed, seed + n), workers)
    with multiprocessing.get_context("spawn").Pool(workers) as p:
        parts = p.map(_draw_starts, [(task, chunk) for chunk in chunks])
    pool = {k: np.concatenate([part[k] for part in parts]) for k in POOL_KEYS}
    if path is not None:
        np.savez(path, **pool)  # pyright: ignore[reportArgumentType] (numpy's stub reads **kwargs as its flags)
    return pool


@dataclass
class Step:
    obs: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    success: torch.Tensor
    spill: torch.Tensor
    nonfinite: torch.Tensor
    valid_fraction: torch.Tensor


def concat(steps: list[Step]) -> Step:
    return Step(*(torch.cat([getattr(s, f.name) for s in steps]) for f in fields(Step)))


class WarpEnv:
    def __init__(self, n: int, pool: Pool, task: TaskName, *, interface: Interface, device: str, seed: int) -> None:
        self.n, self.device, self.interface = n, torch.device(device), interface
        c = Env(task)
        c.reset(seed=0)
        m = c.model
        assert [m.geom_type[g] for g in c.mover_geoms] == [mujoco.mjtGeom.mjGEOM_BOX], "the mover must be one box"
        self.range, self.tol = c.task.range, c.task.tol
        self.goal_stop = task == "F"
        batched: dict[str, int] = dict.fromkeys(BATCHED, n)
        mover_mask = np.zeros(m.ngeom, dtype=np.int32)
        mover_mask[c.mover_geoms] = 1
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(m, batch_sizes=batched)
            self.d = mjw.put_data(m, c.data, nworld=n, nconmax=48, njmax=256)
            self.ik = mjw.put_data(m, c.data, nworld=n, nconmax=48, njmax=256)
            self.contact_ids = wp.array(np.arange(self.d.naconmax, dtype=np.int32), dtype=int)
            self.contact_force = wp.zeros(self.d.naconmax, dtype=wp.spatial_vector)
            self.force_sum = wp.zeros((n, 6), dtype=float)
            self.ramp_from, self.ramp_to = wp.zeros((n, 7), dtype=float), wp.zeros((n, 7), dtype=float)
            self.group_wp = wp.array(c.geom_group.astype(np.int32), dtype=int)
            self.mover_wp = wp.array(mover_mask, dtype=int)
        t, d, mw = wp.to_torch, self.d, self.m
        self.qpos, self.qvel, self.ctrl, self.xpos, self.xmat = t(d.qpos), t(d.qvel), t(d.ctrl), t(d.xpos), t(d.xmat)
        self.xaxis, self.xanchor, self.geom_xpos, self.geom_xmat = t(d.xaxis), t(d.xanchor), t(d.geom_xpos), t(d.geom_xmat)
        self.qfrc_actuator, self.qacc_warmstart = t(d.qfrc_actuator), t(d.qacc_warmstart)
        self.act = t(d.act) if d.act.shape[-1] else None
        self.ik_qpos, self.ik_xmat, self.ik_xaxis = t(self.ik.qpos), t(self.ik.xmat), t(self.ik.xaxis)
        self.force_sum_t, self.ramp_from_t, self.ramp_to_t = t(self.force_sum), t(self.ramp_from), t(self.ramp_to)
        self.body_pos, self.body_quat, self.geom_friction = t(mw.body_pos), t(mw.body_quat), t(mw.geom_friction)
        self.geom_size, self.geom_pos, self.geom_rbound, self.geom_aabb = (t(mw.geom_size), t(mw.geom_pos),
                                                                          t(mw.geom_rbound), t(mw.geom_aabb))
        self.jnt_axis, self.jnt_range = t(mw.jnt_axis), t(mw.jnt_range)
        self.body_inertia, self.body_ipos = t(mw.body_inertia), t(mw.body_ipos)
        self.dof_invweight0, self.body_invweight0 = t(mw.dof_invweight0), t(mw.body_invweight0)

        dev = self.device

        def tensor(x: object, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)

        self.pool = {k: tensor(v) for k, v in pool.items()}
        self.ctrl_lo, self.ctrl_hi = tensor(c.ctrl_lo), tensor(c.ctrl_hi)
        self.plate_mount = tensor(c.plate_mount)
        self.link7, self.plate, self.obj, self.box = c.link7, c.plate_geom, c.object_geom, c.mover_geoms[0]
        self.fixture, self.mover, self.forearm, self.fk_bodies = c.fixture_body, c.mover_body, c.forearm_geom, c.fk_bodies
        self.qadr, self.vadr, self.joint = c.qadr, c.vadr, c.joint
        self.family_geoms = tensor(c.family_geoms, torch.long)
        # Warp places geoms welded to the world once, at put_data; a family that moves or resizes them (H's carcass) must
        # place them itself after every per-world change.
        static = [g for g in c.family_geoms if m.geom_bodyid[g] == c.fixture_body]
        assert all(np.allclose(m.geom_quat[g], (1, 0, 0, 0)) for g in static), "static family geoms must be unrotated"
        self.static_geoms = tensor(static, torch.long)
        self.hinged = c.hinged
        outward = c.task.goal.outward if isinstance(c.task.goal, Fixed) else (0.0, 0.0, 0.0)
        self.outward = tensor(outward)
        self.caps = tensor(c.capsules, torch.long)
        self.cap_radius, self.cap_half = tensor(m.geom_size[c.capsules, 0]), tensor(m.geom_size[c.capsules, 1])
        self.cap_t = torch.linspace(-1.0, 1.0, REACH_POINTS, device=dev)
        self.gen = torch.Generator(device=dev).manual_seed(seed)

        # On CUDA the substep loop is captured once as a graph. Capture cannot use the legacy default stream, so torch
        # moves to a dedicated stream for the rest of the process (the trainer included) and Warp shares it.
        self.stream, self.graph = None, None
        if dev.type == "cuda":
            torch_stream = torch.cuda.current_stream(dev)
            if torch_stream == torch.cuda.default_stream(dev):  # the first env in the process creates it
                torch_stream = torch.cuda.Stream(dev)
                torch.cuda.set_stream(torch_stream)
            self.stream = wp.stream_from_torch(torch_stream)
            with wp.ScopedDevice(device), wp.ScopedStream(self.stream), wp.ScopedCapture() as capture:
                self._substeps()
            self.graph = capture.graph

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(n, *shape, device=dev)

        self.q_target, self.last_action, self.goal = zeros(7), zeros(7), zeros()
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.offset, self.yaw, self.pitch = zeros(3), zeros(), zeros()
        self.held = torch.zeros(n, dtype=torch.bool, device=dev)
        self.held_target, self.held_direction = zeros(3), zeros(3)
        self.start_distance, self.closing, self.valid_closing, self.link_distance = zeros(), zeros(), zeros(), zeros()

    # ---------- geometry ----------

    def _plate_up(self) -> torch.Tensor:
        axis = (self.xmat[:, self.link7] @ self.plate_mount)[..., 2]
        return torch.where(axis[:, 2:3] >= 0, axis, -axis)

    def _distance(self) -> torch.Tensor:
        return (self.qpos[:, self.qadr] - self.goal).abs()

    def _contact_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Env.contact_target. Slide: the ray against the box by the slab test."""
        toward = self.goal - self.qpos[:, self.qadr]
        if self.hinged:
            pos, half = self.geom_pos[:, self.box], self.geom_size[:, self.box]
            local = pos.clone()
            local[:, 0] += torch.where(pos[:, 0] < 0, -1.0, 1.0) * (2 * HINGE_FRACTION - 1) * half[:, 0]
            local += half[:, 1:2] * self.outward
            point = self.xpos[:, self.mover] + (self.xmat[:, self.mover] @ local[..., None])[..., 0]
            world = torch.cross(self.xaxis[:, self.joint], point - self.xanchor[:, self.joint], dim=1)
            world = world * torch.sign(toward)[:, None]
            return point, world / world.norm(dim=1, keepdim=True).clamp(min=1e-9)
        direction = torch.sign(toward)[:, None] * self.xaxis[:, self.joint]
        start = self.xpos[:, self.mover] - 0.4 * direction
        center, rot, half = self.geom_xpos[:, self.box], self.geom_xmat[:, self.box], self.geom_size[:, self.box]
        o = ((start - center)[:, None, :] @ rot)[:, 0]
        v = (direction[:, None, :] @ rot)[:, 0]
        v = torch.where(v.abs() < 1e-12, torch.full_like(v, 1e-12), v)
        t1, t2 = (-half - o) / v, (half - o) / v
        t_near, t_far = torch.minimum(t1, t2).amax(1), torch.maximum(t1, t2).amin(1)
        hit = (t_near <= t_far) & (t_far >= 0)
        t = torch.where(t_near >= 0, t_near, t_far)
        return torch.where(hit[:, None], start + t[:, None] * direction, self.xpos[:, self.mover]), direction

    def _link_distance(self) -> torch.Tensor:
        center, rot, half = self.geom_xpos[:, self.box], self.geom_xmat[:, self.box], self.geom_size[:, self.box]
        cap_c, cap_axis = self.geom_xpos[:, self.caps], self.geom_xmat[:, self.caps, :, 2]
        along = self.cap_t[None, None, :, None] * self.cap_half[None, :, None, None]
        points = cap_c[:, :, None] + along * cap_axis[:, :, None]
        local = ((points - center[:, None, None]) @ rot[:, None]).abs() - half[:, None, None]
        outside = local.clamp(min=0).norm(dim=-1) + local.amax(-1).clamp(max=0)
        return (outside - self.cap_radius[None, :, None]).clamp(min=0).amin((1, 2))

    def _spilled(self) -> torch.Tensor:
        up = self._plate_up()
        offset = self.geom_xpos[:, self.obj] - self.geom_xpos[:, self.plate]
        height = (offset * up).sum(-1)
        radial = (offset - height[:, None] * up).norm(dim=-1)
        return (radial > PLATE_RADIUS) | (height <= 0.0) | (height >= 0.1)

    def _obs(self) -> torch.Tensor:
        q = self.qpos[:, :7]
        target, direction = self._contact_target()
        target = target + self.offset
        c, s = torch.cos(self.yaw), torch.sin(self.yaw)
        x, y, z = c * direction[:, 0] - s * direction[:, 1], s * direction[:, 0] + c * direction[:, 1], direction[:, 2]
        flat = torch.sqrt(x * x + y * y).clamp(min=1e-9)
        elevation = torch.atan2(z, flat) + self.pitch
        direction = torch.stack([torch.cos(elevation) * x / flat, torch.cos(elevation) * y / flat, torch.sin(elevation)], 1)
        if self.interface == "freeze":
            target = torch.where(self.held[:, None], self.held_target, target)
            direction = torch.where(self.held[:, None], self.held_direction, direction)
            self.held |= self.link_distance < OCCLUSION
            self.held_target, self.held_direction = target.clone(), direction.clone()
        forearm = self.geom_xpos[:, self.forearm]
        return torch.cat([q, self.qvel[:, :7], self.q_target - q, self.last_action, target - forearm, direction,
                          self.xpos[:, self.fk_bodies[0]], forearm, self.xpos[:, self.fk_bodies[1]]], 1)

    # ---------- reset ----------

    def _kinematics(self) -> None:
        mjw.kinematics(self.m, self.d)
        mjw.com_pos(self.m, self.d)
        if len(self.static_geoms):
            w, x, y, z = self.body_quat[:, self.fixture].unbind(1)
            rot = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                               2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                               2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
            g = self.static_geoms
            self.geom_xpos[:, g] = self.body_pos[:, self.fixture, None] + (rot[:, None] @ self.geom_pos[:, g, :, None])[..., 0]
            self.geom_xmat[:, g] = rot[:, None]

    def reset_worlds(self, mask: torch.Tensor) -> None:
        idx = mask.nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            return
        k = torch.randint(len(self.pool["qpos"]), (len(idx),), generator=self.gen, device=self.device)
        p = {name: v[k] for name, v in self.pool.items()}
        self.qpos[idx], self.qvel[idx], self.qacc_warmstart[idx] = p["qpos"], p["qvel"], 0.0
        if self.act is not None:
            self.act[idx] = 0.0
        self.q_target[idx], self.ctrl[idx], self.goal[idx] = p["q_target"], p["q_target"], p["goal"][:, 0]
        self.body_pos[idx, self.fixture], self.body_quat[idx, self.fixture] = p["fixture_pos"], p["fixture_quat"]
        self.geom_friction[idx, self.obj] = p["friction"]
        rows, g = idx[:, None], self.family_geoms
        self.geom_size[rows, g], self.geom_pos[rows, g] = p["geom_size"], p["geom_pos"]
        self.geom_rbound[rows, g], self.geom_aabb[rows, g] = p["geom_rbound"], p["geom_aabb"]
        self.jnt_axis[idx, self.joint] = p["jnt_axis"]
        self.body_inertia[idx, self.mover], self.body_ipos[idx, self.mover] = p["body_inertia"], p["body_ipos"]
        self.dof_invweight0[idx, self.vadr], self.body_invweight0[idx, self.mover] = p["dof_invweight0"], p["body_invweight0"]
        if self.goal_stop:
            self.jnt_range[idx, self.joint, 1] = p["goal"][:, 0]
        u = torch.rand(len(idx), 3, generator=self.gen, device=self.device)
        v = torch.randn(len(idx), 3, generator=self.gen, device=self.device)
        self.offset[idx] = MAX_OFFSET * u[:, :1] * v / v.norm(dim=1, keepdim=True)
        self.yaw[idx], self.pitch[idx] = MAX_ANGLE * (2 * u[:, 1] - 1), MAX_ANGLE * (2 * u[:, 2] - 1)
        self.held[idx] = False
        self.last_action[idx], self.steps[idx] = 0.0, 0
        self.closing[idx], self.valid_closing[idx] = 0.0, 0.0
        self._kinematics()
        self.start_distance[idx] = self._distance()[idx]
        self.link_distance[idx] = self._link_distance()[idx]

    def reset(self) -> torch.Tensor:
        self.reset_worlds(torch.ones(self.n, dtype=torch.bool, device=self.device))
        return self._obs()

    # ---------- step ----------

    def _wrist_targets(self, arm: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Env._level: link 7's rotational Jacobian over joints 5-7 is their world axes."""
        self.ik_qpos.copy_(self.qpos)
        self.ik_qpos[:, :4] = arm
        lo, hi = q[:, 4:7] - MAX_LEAD, q[:, 4:7] + MAX_LEAD
        eye = 1e-4 * torch.eye(3, device=self.device)
        for _ in range(3):
            mjw.kinematics(self.m, self.ik)
            normal = self.ik_xmat[:, self.link7, :, 1]
            up = torch.zeros_like(normal)
            up[:, 2] = torch.where(normal[:, 2] >= 0, 1.0, -1.0)
            error = torch.cross(normal, up, dim=1)
            jac = self.ik_xaxis[:, 4:7].transpose(1, 2)
            step = (jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + eye, error[..., None]))[..., 0]
            self.ik_qpos[:, 4:7] = torch.minimum(torch.maximum(self.ik_qpos[:, 4:7] + step, lo), hi)
        return torch.minimum(torch.maximum(self.ik_qpos[:, 4:7], self.ctrl_lo[4:]), self.ctrl_hi[4:])

    def _substeps(self) -> None:
        self.force_sum.zero_()
        for k in range(FRAME_SKIP):
            wp.launch(_ramp_ctrl, dim=(self.n, 7), inputs=[self.ramp_from, self.ramp_to, (k + 1) / FRAME_SKIP, self.d.ctrl])
            mjw.step(self.m, self.d)
            mjw.contact_force(self.m, self.d, self.contact_ids, to_world_frame=False,
                              force=self.contact_force)  # pyright: ignore[reportArgumentType] (wp.zeros is typed as Array)
            wp.launch(_accumulate_forces, dim=self.d.naconmax,
                      inputs=[self.d.nacon, self.d.contact.geom, self.d.contact.worldid, self.contact_force, self.group_wp,
                              self.mover_wp, self.obj, self.force_sum])

    def step(self, action: torch.Tensor) -> Step:
        action = action.clamp(-1.0, 1.0)
        q, previous = self.qpos[:, :7].clone(), self.q_target.clone()
        arm = torch.minimum(torch.maximum(previous[:, :4] + ACTION_SCALE * action, q[:, :4] - MAX_LEAD), q[:, :4] + MAX_LEAD)
        arm = torch.minimum(torch.maximum(arm, self.ctrl_lo[:4]), self.ctrl_hi[:4])
        wrist = self._wrist_targets(arm, q)
        last_action = torch.cat([action, (wrist - previous[:, 4:]) / ACTION_SCALE], 1)
        self.q_target = torch.minimum(torch.maximum(torch.cat([arm, wrist], 1), self.ctrl_lo), self.ctrl_hi)
        self.ramp_from_t.copy_(previous)
        self.ramp_to_t.copy_(self.q_target)

        distance_before = self._distance()
        if self.graph is None:
            self._substeps()
        else:
            with wp.ScopedStream(self.stream):
                wp.capture_launch(self.graph)
        forces = self.force_sum_t / FRAME_SKIP
        distance = self._distance()
        closed = distance_before - distance

        allowed, wrong = forces[:, 1:4].sum(1), forces[:, 0] + forces[:, 4] + forces[:, 5]
        paid = ((allowed > F_MIN) & (wrong == 0.0)) * closed.clamp(min=0)
        self.closing += closed.clamp(min=0)
        self.valid_closing += paid
        link_before, self.link_distance = self.link_distance, self._link_distance()
        reward = (W_PROGRESS * DOOR_RANGE / self.range * (paid - (-closed).clamp(min=0))
                  + W_REACH * (torch.exp(-self.link_distance / REACH_SCALE) - torch.exp(-link_before / REACH_SCALE))
                  - W_WRONG * (wrong > 0)
                  - W_FORCE * ((allowed + wrong - F_MAX).clamp(min=0) / F_MAX).clamp(max=1.0)
                  - W_ENERGY * (self.qfrc_actuator[:, :7] * self.qvel[:, :7]).abs().sum(1))
        success = distance < self.tol
        earned = (self.valid_closing / (self.start_distance - distance).clamp(min=1e-9)).clamp(max=1.0)
        spill = ~success & self._spilled()
        reward = reward + success * SUCCESS_BONUS * earned - spill * SPILL_PENALTY
        # A diverged world (seen after "solver iterations limit" warnings) would poison the trainer's normalisation, so
        # it ends now with zero reward and restarts from the pool.
        nonfinite = ~(torch.isfinite(self.qpos).all(1) & torch.isfinite(self.qvel).all(1) & torch.isfinite(reward))
        reward = torch.where(nonfinite, torch.zeros_like(reward), reward)
        success, spill = success & ~nonfinite, spill & ~nonfinite
        self.last_action = last_action
        self.steps += 1
        terminated = success | spill | nonfinite
        truncated = ~terminated & (self.steps >= EPISODE_STEPS)
        valid_fraction = torch.where(self.closing > 1e-6, self.valid_closing / self.closing.clamp(min=1e-9),
                                     torch.zeros_like(self.closing))
        done = terminated | truncated
        obs = self._obs()  # before any reset: the same kinematics as C's observation
        if done.any():
            self.reset_worlds(done)  # recomputes kinematics in every world, so only the reset rows are replaced
            obs = torch.where(done[:, None], self._obs(), obs)
        obs = torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return Step(obs, reward, terminated, truncated, success, spill, nonfinite, valid_fraction)

