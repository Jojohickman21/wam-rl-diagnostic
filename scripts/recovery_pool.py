"""Recovery-practice starts (decisions/2026-12-02-recovery-practice.md): perturbed mid-push states from s2k's rollouts.

s2k (training seed `seed`) runs on fresh scenes of a training family (F or H) with the one-look interface K. From each
episode, up to STATES_PER_EPISODE moments between first contact and 90% closed are taken; joints 1-4 get Gaussian noise
(NOISE rad), the wrist is re-levelled and the tray object placed on the plate as reset does, the start is rejected if it
fails reset's checks, and it settles for 250 ms. Saved in the training pool format (warp_env.POOL_KEYS).

    python scripts/recovery_pool.py <F|H> <seed> <n> <out.npz>
"""
import sys

import mujoco
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import interface_probe as ip  # noqa: E402
from wam.close_cabinet import MIN_TRAY_HEIGHT, SETTLE_STEPS, START_TILT  # noqa: E402
from wam.warp_env import POOL_KEYS, pool_row  # noqa: E402

task, seed, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
NOISE, STATES_PER_EPISODE, TRIES = 0.15, 10, 5
ip.BASE = 9_800_000 + 100_000 * seed + (0 if task == "F" else 50_000)  # disjoint from the evaluation scenes (9,500,000)
rng = np.random.default_rng(seed * 7 + (task == "H"))
path, mean, var = ip.normaliser("s2k", seed)
w = torch.load(path, map_location="cpu", weights_only=True)
keep = [i for i in range(46) if i not in (28, 35, 36)]
actor = nn.Sequential(nn.Linear(43, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("actor_mean.")})
ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = "K", True
env = ip.InterfaceEnv(task=task, conditioning="contact_fk", goal_stop=task == "F")
m, d = env.model, env.data
rows, episodes, rejected = {k: [] for k in POOL_KEYS}, 0, 0
while len(rows["qpos"]) < n:
    obs, _ = env.reset()
    episodes += 1
    snaps, touched = [], False
    for t in range(250):
        x = np.clip((obs[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            a = actor(torch.tensor(x)[None])[0].clamp(-1, 1).numpy()
        obs, _, done, _, info = env.step(a)
        touched |= info["force/door_link4"] + info["force/door_link5"] + info["force/door_link6"] > 1.0
        progress = 1 - env._distance() / env.start_distance
        if touched and progress < 0.9 and not done:
            snaps.append((d.qpos.copy(), d.qvel.copy()))
        if done:
            break
    picks = rng.choice(len(snaps), min(STATES_PER_EPISODE, len(snaps)), replace=False) if snaps else []
    for k in picks:
        qpos, _ = snaps[k]
        for _ in range(TRIES):
            d.qpos[:], d.qvel[:], d.act[:] = qpos, 0.0, 0.0
            d.qpos[:4] = np.clip(qpos[:4] + rng.normal(0.0, NOISE, 4), env.ctrl_range[:4, 0], env.ctrl_range[:4, 1])
            env._level_plate()
            env._place_object()
            mujoco.mj_forward(m, d)
            if (d.ncon == 0 and env._plate_tilt() < START_TILT and env._outside_door()
                    and d.geom_xpos[env.plate_geom][2] > MIN_TRAY_HEIGHT):
                break
        else:
            rejected += 1
            continue
        env.q_target = d.qpos[:7].copy()
        d.ctrl[:] = env.q_target
        for _ in range(SETTLE_STEPS):
            mujoco.mj_step(m, d)
        if env._spilled() or env._distance() < env.spec_["tol"]:
            rejected += 1
            continue
        d.time = 0.0
        pool_row(env, rows)
        if len(rows["qpos"]) >= n:
            break
pool = {k: np.array(v) for k, v in rows.items()}
np.savez(out, **pool)
print(f"{task} seed {seed}: {len(pool['qpos'])} starts from {episodes} episodes, {rejected} rejected, mujoco {mujoco.__version__}")
