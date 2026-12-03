"""T0 curvature, friction and distance-from-training tests (decisions/2026-12-02-t0-curvature.md).

    python scripts/t0_curve.py <task> <arm> <seed> <out.npz>

Arms: K; live_dir (target frozen, true direction live, same yaw bias); rot+20 / rot-20 (after the freeze the frozen
direction is turned 20 degrees counter-clockwise / clockwise); mu1.5 (door friction 1.5); mu0.2 (door and link 4-6
capsule friction 0.2, since a contact takes the larger of its two values). Logs per control step: progress, touching,
forearm horizontal velocity, frozen and true push direction, held flag, and the normalised 43-number policy input.
"""
import sys

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import interface_probe as ip  # noqa: E402
from interface_probe import yawed  # noqa: E402
from wam.tasks import TaskEnv  # noqa: E402

task, arm, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if task.endswith("ref"):  # training-distribution reference: fresh scenes of a training family
    task, ip.BASE = task[:-3], 9_600_000
episodes, steps = [], []
_, mean, var = ip.normaliser("s2k", seed)
keep = [i for i in range(46) if i not in (28, 35, 36)]


class Env(ip.InterfaceEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        m = self.model
        if arm.startswith("mu"):
            mu = float(arm[2:])
            m.geom_friction[self.mover_geoms[0], 0] = mu
            if mu < 0.5:
                for g in self.allowed_capsules:
                    m.geom_friction[g, 0] = mu

    def contact_target(self):
        target, direction = super().contact_target()
        if self.held is None:
            return target, direction
        if arm == "live_dir":
            return target, yawed(TaskEnv.contact_target(self)[1], self.yaw)
        if arm.startswith("rot"):
            return target, yawed(direction, float(arm[3:]))
        return target, direction

    def reset(self, **kwargs):
        if steps:
            episodes.append(np.array(steps, np.float32))
            steps.clear()
        obs, info = super().reset(**kwargs)
        self.fore = self.data.geom_xpos[self.forearm_geom].copy()
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        fore = self.data.geom_xpos[self.forearm_geom].copy()
        v, self.fore = (fore - self.fore) / 0.02, fore
        seen = self.contact_target()[1]
        true = TaskEnv.contact_target(self)[1]
        touch = info["force/door_link4"] + info["force/door_link5"] + info["force/door_link6"] > 1.0
        x = np.clip((obs[keep] - mean[keep] if len(mean) == 46 else obs[keep] - mean) / np.sqrt((var[keep] if len(var) == 46 else var) + 1e-8), -10, 10)
        steps.append(np.concatenate([[1 - self._distance() / self.start_distance, touch, self.held is not None,
                                      info["force/door_link4"] + info["force/door_link5"] + info["force/door_link6"]],
                                     v[:2], seen[:2], true[:2], x]))
        return obs, r, term, trunc, info


ip.InterfaceEnv = Env
rows = ip.run_policy("K" if arm != "C0" else "C0", task, "s2k", seed, False)
episodes.append(np.array(steps, np.float32))
np.savez_compressed(out, rows=rows, **{f"e{i}": e for i, e in enumerate(episodes)})
