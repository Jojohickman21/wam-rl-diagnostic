"""Score a trained policy or a scripted push on one task in C MuJoCo, on the paired scenes BASE .. BASE + scenes - 1.

    python scripts/evaluate.py F onelook --policy s2k:1 [--scenes 200] [--out rows.npz] [--video clips/]
    python scripts/evaluate.py T0 perfect --script staged2

`perfect` gives the simulator's live contact target; `onelook` the interface diagnostic's arm K (log.md 2026-11-29):
1 cm of offset and 5 degrees of yaw per scene, frozen once links 4-6 come within 5 cm of the mover.
Rows: success, valid fraction, spill, timeout. Forearm-only success is success with valid fraction >= 0.9.

The scripted push (log.md 2026-11-27) drives one forearm point by damped least squares on joints 1-4, from what the
policy is told: the contact target and push direction. "direct" goes to OFFSET behind the target and pushes along the
direction. "staged2" first stops at STANDOFF in front of the face (handing off early if it stalls), slides the driven
point along the forearm until the push starts, and falls back to the standoff if the forearm loses the mover.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

import imageio
import mujoco
import numpy as np
import numpy.typing as npt

from wam.env import (
    ACTION_SCALE,
    EPISODE_STEPS,
    FOREARM,
    LINK4,
    LINK5,
    LINK6,
    TASKS,
    Env,
    Info,
    OneLook,
    Perfect,
    TaskName,
)
from wam.policy import Frozen

BASE = 9_500_000
GAIN, DAMPING, PUSH_STEP, REACHED = 0.5, 1e-3, 0.008, 0.015
FOREARM_POINTS = ("link4_c3", "link5_c1", "link5_c2", "link5_c3")  # elbow end to wrist end
OFFSET = 0.04 + 0.01  # capsule radius + margin; the target is already on the surface
STANDOFF, AT_STANDOFF, HANDOFF_NEAR = 0.15, 0.03, 0.06
CAP = 0.5  # no joint faster than half rate: at full rate the push throws the tray object
LOSS, STALL, MAX_REACQUIRE = 0.03, 0.0005, 3  # frozen on F, T0, T1 (log.md 2026-11-27)


class Push:
    def __init__(self, env: Env, mode: Literal["direct", "staged2"]) -> None:
        self.env, self.staged = env, mode == "staged2"
        self.geoms = {name: env.model.geom(name).id for name in FOREARM_POINTS}
        self.reset()

    def reset(self) -> None:
        self.point, self.pushing, self.standoff_done = FOREARM, False, not self.staged
        self.error, self.previous_error, self.reacquires = 0.0, np.inf, 0

    def act(self) -> npt.NDArray[np.float32]:
        env = self.env
        xpos = env.data.geom_xpos
        target, direction = env.seen_target()
        if self.pushing:
            goal = xpos[self.geoms[self.point]] + PUSH_STEP / GAIN * direction
        else:
            goal = target - (OFFSET if self.standoff_done else STANDOFF) * direction
            if self.staged:
                self.point = min(FOREARM_POINTS, key=lambda g: np.linalg.norm(xpos[self.geoms[g]] - goal))
        geom = self.geoms[self.point]
        point = xpos[geom]
        jac = np.zeros((3, env.model.nv))
        mujoco.mj_jac(env.model, env.data, jac, None, point, env.model.geom_bodyid[geom])
        j4 = jac[:, :4]
        dq = j4.T @ np.linalg.solve(j4 @ j4.T + DAMPING * np.eye(3), GAIN * (goal - point))
        action = np.clip(dq / ACTION_SCALE, -1.0, 1.0).astype(np.float32)
        self.error = float(np.linalg.norm(goal - point))
        return action * min(1.0, CAP / max(np.abs(action).max(), 1e-9))

    def observe(self, info: Info) -> None:
        f = info.forces
        forearm = f[LINK4] + f[LINK5] + f[LINK6] if self.staged else f[LINK5]
        if not self.standoff_done:
            stalled = self.staged and self.error < HANDOFF_NEAR and self.previous_error - self.error < STALL
            self.standoff_done, self.previous_error = self.error < AT_STANDOFF or stalled, self.error
            return
        self.pushing |= self.error < REACHED or forearm > 0
        lost = self.staged and self.pushing and self.reacquires < MAX_REACQUIRE and self.env.link_distance > LOSS
        if lost:
            self.pushing, self.standoff_done, self.previous_error = False, False, np.inf
            self.reacquires += 1


def evaluate(env: Env, controller: Frozen | Push, *, onelook: bool, scenes: int, video: Path | None) -> npt.NDArray[np.float64]:
    renderer = mujoco.Renderer(env.model, 480, 640) if video else None
    rows: list[tuple[float, float, float, float]] = []
    for i in range(scenes):
        rng = np.random.default_rng([i, 77])
        v = rng.normal(size=3)
        env.view = OneLook(0.01 * v / np.linalg.norm(v), 5.0 * rng.choice([-1.0, 1.0])) if onelook else Perfect()
        obs = env.reset(seed=BASE + i)
        if isinstance(controller, Push):
            controller.reset()
        frames: list[npt.ArrayLike] = []
        terminated, info = False, None
        for _ in range(EPISODE_STEPS):
            match controller:
                case Frozen():
                    action = controller(obs)
                case Push():
                    action = controller.act()
            obs, _, terminated, info = env.step(action)
            if isinstance(controller, Push):
                controller.observe(info)
            if renderer:
                renderer.update_scene(env.data, "overview")
                frames.append(renderer.render())
            if terminated:
                break
        assert info is not None
        rows.append((info.success, info.valid_fraction, info.spill, not terminated))
        if video:
            imageio.mimsave(video / f"{env.name}_{i}.mp4", frames, fps=50)
    return np.array(rows, float)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=list(TASKS))
    p.add_argument("view", choices=["perfect", "onelook"])
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--policy", metavar="EXP:SEED")
    who.add_argument("--script", choices=["direct", "staged2"])
    p.add_argument("--scenes", type=int, default=200)
    p.add_argument("--out", type=Path)
    p.add_argument("--video", type=Path, help="directory for one clip per scene")
    args = p.parse_args()
    task: TaskName = args.task
    env = Env(task)
    if args.policy:
        exp, seed = args.policy.split(":")
        controller: Frozen | Push = Frozen(exp, int(seed))
    else:
        controller = Push(env, args.script)
    if args.video:
        args.video.mkdir(parents=True, exist_ok=True)
    rows = evaluate(env, controller, onelook=args.view == "onelook", scenes=args.scenes, video=args.video)
    if args.out:
        np.savez(args.out, rows=rows)
    won = rows[:, 0] > 0
    print(f"{args.policy or args.script} on {task} ({args.view}, {len(rows)} scenes): success {won.mean():.3f} | "
          f"forearm-only {np.mean(won & (rows[:, 1] >= 0.9)):.3f} | spill {rows[:, 2].mean():.3f} | "
          f"timeout {rows[:, 3].mean():.3f}")


if __name__ == "__main__":
    main()
