"""Is the wrist leveler in trouble late in T0's push? (decisions/2026-12-02-t0-curvature.md)

    python scripts/t0_leveler.py <task> <seed> <out.npz>

Per control step: progress, plate tilt, wrist (joints 5-7) distance to limits, whether the wrist target was clipped by
the lead limit or the joint range, the smallest singular value of link 7's rotational Jacobian over joints 5-7, the
largest joint 1-4 lead, and the largest |action|.
"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import interface_probe as ip  # noqa: E402
from wam.close_cabinet import MAX_LEAD  # noqa: E402

task, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
episodes, steps = [], []


class Env(ip.InterfaceEnv):
    def reset(self, **kwargs):
        if steps:
            episodes.append(np.array(steps, np.float32))
            steps.clear()
        return super().reset(**kwargs)

    def _wrist_targets(self, arm):
        wrist = super()._wrist_targets(arm)
        q, lo, hi = self.data.qpos[4:7], self.ctrl_range[4:, 0], self.ctrl_range[4:, 1]
        self.clip_lead = bool(np.any(np.isclose(np.abs(wrist - q), MAX_LEAD, atol=1e-9)))
        self.clip_range = bool(np.any(np.isclose(wrist, lo) | np.isclose(wrist, hi)))
        return wrist

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        m, d = self.model, self.data
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, None, jac, self.link7)
        q, lo, hi = d.qpos[:7], self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        margin = np.minimum(q - lo, hi - q)[4:7]
        steps.append([1 - self._distance() / self.start_distance, np.degrees(self._plate_tilt()), *margin,
                      self.clip_lead, self.clip_range, np.linalg.svd(jac[:, 4:7], compute_uv=False)[-1],
                      np.abs(self.q_target[:4] - q[:4]).max(), np.abs(action).max(), *q[4:7]])
        return obs, r, term, trunc, info


ip.InterfaceEnv = Env
rows = ip.run_policy("K", task, "s2k", seed, False)
episodes.append(np.array(steps, np.float32))
np.savez_compressed(out, rows=rows, **{f"e{i}": e for i, e in enumerate(episodes)})
