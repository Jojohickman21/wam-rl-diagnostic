"""Does T0's failure follow the push direction the policy sees, or the geometry? (log.md 2026-12-01)

Each T0 scene is rotated about the robot's base by beta degrees after its reset, with joint 1, the tray object and K's
target bias, so the physics is unchanged and only the world-frame observations differ. F: direction drawn inside the
band left out of training.

    python scripts/t0_rotate.py T0 <beta> <seed> <out.npz>       python scripts/t0_rotate.py Fband 0 <seed> <out.npz>
"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import interface_probe as ip  # noqa: E402
from wam.tasks import TASKS, TaskEnv  # noqa: E402

task, beta, seed, out = sys.argv[1], np.radians(float(sys.argv[2])), int(sys.argv[3]), sys.argv[4]
log, orig = [], ip.InterfaceEnv
c, s = np.cos(beta), np.sin(beta)
Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
turn = np.array([np.cos(beta / 2), 0, 0, np.sin(beta / 2)])


class Env(orig):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if task == "T0" and beta:
            m, d = self.model, self.data
            m.body_pos[self.fixture_body] = Rz @ m.body_pos[self.fixture_body]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, turn, m.body_quat[self.fixture_body])
            m.body_quat[self.fixture_body] = q
            self.cabinet_yaw += beta
            d.qpos[0] += beta
            a, v = self.object_qpos, self.object_qvel
            d.qpos[a:a + 3] = Rz @ d.qpos[a:a + 3]
            mujoco.mju_mulQuat(q, turn, d.qpos[a + 3:a + 7].copy())
            d.qpos[a + 3:a + 7] = q
            d.qvel[v:v + 3] = Rz @ d.qvel[v:v + 3]  # free-joint angular velocity is in the body frame
            d.qacc_warmstart[v:v + 3] = Rz @ d.qacc_warmstart[v:v + 3]
            self.q_target[0] += beta
            d.ctrl[:] = self.q_target
            self.offset = Rz @ self.offset
            mujoco.mj_forward(m, d)
            self.held = None
            obs, info = self._finish_reset()
        p, v = TaskEnv.contact_target(self)
        log.append([np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(self.cabinet_yaw - beta) if task == "T0" else 0.0,
                    np.linalg.norm(p[:2]), self.data.qpos[0], self.model.geom_friction[self.object_geom, 0]])
        return obs, info


if task == "Fband":
    TASKS["F"]["family"]["arcs"] = ((np.radians(10), np.radians(50), 0.0),)
    TASKS["F"]["family"]["held_out"] = None
    sys.argv.append("stop")
ip.InterfaceEnv = Env
rows = ip.run_policy("K", "F" if task == "Fband" else task, "s2k", seed, False)
np.savez(out, rows=rows, log=np.array(log))
