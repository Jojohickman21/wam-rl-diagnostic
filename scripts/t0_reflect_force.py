"""Does s2k push T0 harder when T0 is shown reflected? (decisions/2026-12-02-t0-curvature.md)

    python scripts/t0_reflect_force.py <seed> <reflect 0|1> <out.npz>
"""
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import interface_probe as ip  # noqa: E402

seed, reflect, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
sign = np.ones(46, np.float32)
sign[[b + j for b in (0, 7, 14, 21) for j in (0, 2, 4, 6)] + [30, 33, 38, 41, 44]] = -1
act_sign = np.array([-1, 1, -1, 1], np.float32)
path, mean, var = ip.normaliser("s2k", seed)
w = torch.load(path, map_location="cpu", weights_only=True)
keep = [i for i in range(46) if i not in (28, 35, 36)]
actor = nn.Sequential(nn.Linear(43, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("actor_mean.")})
ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = "K", True
env, rows, eps = ip.InterfaceEnv(task="T0", conditioning="contact_fk"), [], []
for i in range(ip.SCENES):
    obs, _ = env.reset()
    fore, log = env.data.geom_xpos[env.forearm_geom].copy(), []
    for t in range(250):
        o = obs * sign if reflect else obs
        with torch.no_grad():
            a = actor(torch.tensor(np.clip((o[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32))[None])[0].clamp(-1, 1).numpy()
        obs, _, done, _, info = env.step(a * act_sign if reflect else a)
        f = env.data.geom_xpos[env.forearm_geom].copy()
        log.append((1 - env._distance() / env.start_distance, info["force/door_link4"] + info["force/door_link5"] + info["force/door_link6"],
                    np.abs(a).max(), np.linalg.norm((f - fore)[:2]) / 0.02))
        fore = f
        if done:
            break
    rows.append((info["task/success"], info["task/valid_fraction"], info["task/spill"], float(not done)))
    eps.append(np.array(log, np.float32))
np.savez_compressed(out, rows=np.array(rows), **{f"e{i}": e for i, e in enumerate(eps)})
