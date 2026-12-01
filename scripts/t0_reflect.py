"""Does s2k fail on T0 only because it trained on the other handedness? (log.md 2026-11-30)

Reflects every observation across the robot's sagittal plane before the policy sees it and its action afterwards.

    python scripts/t0_reflect.py <task> <arm> <exp> <seed> <reflect 0|1> <out.npz>
"""
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "scripts")
import interface_probe as ip  # noqa: E402

task, arm, exp, seed, reflect, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
sign = np.ones(46, np.float32)
for block in (0, 7, 14, 21):  # q, qvel, target lead, last action: joints 1, 3, 5, 7
    sign[[block + j for j in (0, 2, 4, 6)]] = -1
sign[[30, 33, 38, 41, 44]] = -1  # y of the contact vector, push direction and the three FK points
act_sign = np.array([-1, 1, -1, 1], np.float32)
path, mean, var = ip.normaliser(exp, seed)
w = torch.load(path, map_location="cpu", weights_only=True)
keep = [i for i in range(46) if i not in (28, 35, 36)]
actor = nn.Sequential(nn.Linear(43, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("actor_mean.")})
ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = arm, True
env, rows = ip.InterfaceEnv(task=task, conditioning="contact_fk", goal_stop=True), []
for i in range(ip.SCENES):
    obs, _ = env.reset()
    for t in range(250):
        o = obs * sign if reflect else obs
        x = np.clip((o[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            a = actor(torch.tensor(x)[None])[0].clamp(-1, 1).numpy()
        obs, _, done, _, info = env.step(a * act_sign if reflect else a)
        if done:
            break
    rows.append((info["task/success"], info["task/valid_fraction"], info["task/spill"], float(not done)))
np.savez(out, rows=np.array(rows))
