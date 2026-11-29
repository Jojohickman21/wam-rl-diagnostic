"""Why a policy scores differently in Warp and C: one outcome per scene, same scenes in each engine (log.md 2026-11-29).

Scene i is TaskEnv(task).reset(seed=base + i): `train` scenes are the start pool the run trained on, `fresh` are unseen.
Actions are the mean, or sampled at the training std of 0.5. Saves per-scene outcome and length.

    python scripts/warp/gap_probe.py <c|warp> <exp> <seed> <task> <train|fresh> <mean|noisy> <n> <out.npz>
"""
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
engine, exp, seed, task, scenes, action_mode, n, out = sys.argv[1:9]
seed, n = int(seed), int(n)
base = {"F": 1_000_000, "H": 2_000_000}[task] + 100_000 * seed if scenes == "train" else 9_000_000
path = glob.glob(f"runs/WamFamilyContactFK-v0__{exp}__{seed}__*/{exp}.cleanrl_model")[0]
weights = torch.load(path, map_location="cpu", weights_only=True)
actor = nn.Sequential(nn.Linear(46, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in weights.items() if k.startswith("actor_mean.")})
st = np.load(Path(path).with_name("obs_rms.npz"))
mean, var = (torch.tensor(st[k][0], dtype=torch.float32) for k in ("mean", "var"))
noise = torch.Generator().manual_seed(0)


def act(obs):
    with torch.no_grad():
        a = actor(((obs - mean) / torch.sqrt(var + 1e-8)).clamp(-10, 10))
    return (a + 0.5 * torch.randn(a.shape, generator=noise) if action_mode == "noisy" else a).clamp(-1, 1)


outcome, length = np.full(n, 2), np.full(n, 250)  # 0 success, 1 spill, 2 timeout
if engine == "c":
    from wam.tasks import TaskEnv
    env = TaskEnv(task=task, conditioning="contact_fk")
    for i in range(n):
        obs, _ = env.reset(seed=base + i)
        for t in range(250):
            obs, _, term, _, info = env.step(act(torch.tensor(obs)[None])[0].numpy())
            if term:
                outcome[i], length[i] = (0 if info["task/success"] else 1), t + 1
                break
else:
    import mujoco_warp  # noqa: F401
    from wam import warp_env
    pool = warp_env.start_pool(n, seed=base, task=task)
    env = warp_env.WarpFamilyEnv(n, pool, device="cpu", task=task)
    real, first = torch.randint, [True]
    torch.randint = lambda *a, **k: torch.arange(n) if first[0] else real(*a, **k)  # world i starts in scene i
    obs = env.reset()
    first[0], live = False, torch.ones(n, dtype=torch.bool)
    for t in range(250):
        obs, _, term, trunc, info = env.step(act(obs))
        ended = term & live
        for i in ended.nonzero()[:, 0].tolist():
            outcome[i], length[i] = (0 if info["success"][i] else 1), t + 1
        live &= ~(term | trunc)
        if not live.any():
            break
np.savez(out, outcome=outcome, length=length)
