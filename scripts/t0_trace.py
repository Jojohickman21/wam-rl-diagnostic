"""Why s2k fails on T0 under the one-shot interface (log.md 2026-11-30): per-step traces on the Stage 1 scenes.

Arms as interface_probe.py, plus HT / HD: only the target / only the direction freezes at the occlusion distance.

    python scripts/t0_trace.py <task> <arm> <exp> <seed> <out.npz> [steps]
"""
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "scripts")
import interface_probe as ip  # noqa: E402
from wam.tasks import TaskEnv  # noqa: E402

task, arm, exp, seed, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 250


class Env(ip.InterfaceEnv):
    def contact_target(self):
        if arm not in ("HT", "HD"):
            return super().contact_target()
        target, direction = TaskEnv.contact_target(self)
        if self.held is None and self._link_distance() < ip.OCCLUSION:
            self.held = target, direction
        if self.held is None:
            return target, direction
        return (self.held[0], direction) if arm == "HT" else (target, self.held[1])


path, mean, var = ip.normaliser(exp, seed)
w = torch.load(path, map_location="cpu", weights_only=True)
n = w["actor_mean.0.weight"].shape[1]
keep = [i for i in range(46) if n == 46 or i not in (28, 35, 36)]
actor = nn.Sequential(nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("actor_mean.")})
ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = (arm if arm not in ("HT", "HD") else "C0"), True
env = Env(task=task, conditioning="contact_fk")
jac = np.zeros((3, env.model.nv))
trace, outcome = np.full((ip.SCENES, steps, 16), np.nan, np.float32), np.zeros((ip.SCENES, 4))
for i in range(ip.SCENES):
    obs, _ = env.reset()
    for t in range(steps):
        x = np.clip((obs[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            raw = actor(torch.tensor(x)[None])[0].numpy()
        obs, _, done, _, info = env.step(np.clip(raw, -1, 1))
        q = env.data.qpos[:7]
        margin = [min(q[j] - env.ctrl_range[j, 0], env.ctrl_range[j, 1] - q[j]) for j in (1, 3, 5)]
        target, direction = TaskEnv.contact_target(env)
        seen, seen_dir = env.contact_target()
        fore = env.data.geom_xpos[env.forearm_geom]
        trace[i, t] = [1 - env._distance() / env.start_distance, info["force/door_link4"], info["force/door_link5"], info["force/door_link6"],
                       info["force/door_ee"], info["force/door_upper"], info["force/scene"], env._link_distance(), min(margin),
                       np.abs(env.q_target[:4] - q[:4]).max(), np.abs(raw).max(), np.linalg.norm(env.data.qvel[:4]),
                       np.linalg.norm(target - seen), np.degrees(np.arccos(np.clip(direction @ seen_dir, -1, 1))),
                       np.linalg.norm(fore - target), int(np.argmin(margin))]
        if done:
            break
    outcome[i] = info["task/success"], info["task/valid_fraction"], info["task/spill"], t + 1
np.savez(out, trace=trace, outcome=outcome)
