"""Does the stale body BVH of resized family geoms explain the C-Warp gap? (log.md 2026-11-29)

Run it on v2 (09f71d3): v3 refits the BVH in reset, so `asis` no longer shows the bug. Fresh gap_probe scenes, mean action, C engine. After each reset: `asis` changes nothing, `bvh` rewrites only bvh_aabb of
the resized bodies from the current geoms, `nomid` only disables midphase. Counts 1 kHz-substep-end states with an arm
geom > 1 mm inside a family geom and no contact between the two. Policies: w2bh seeds 1-3.

    python scripts/warp/bvh_probe.py <asis|bvh|nomid> <task> <seed> <n> <out.npz> [scene_base] [exp]
"""
import glob
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from wam.tasks import TaskEnv  # noqa: E402

mode, task, seed, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
base = int(sys.argv[6]) if len(sys.argv) > 6 else 9_000_000
exp = sys.argv[7] if len(sys.argv) > 7 else "w2bh"
path = glob.glob(f"runs/WamFamilyContactFK-v0__{exp}__{seed}__*/{exp}.cleanrl_model")[0]
w = torch.load(path, map_location="cpu", weights_only=True)
actor = nn.Sequential(nn.Linear(46, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
actor.load_state_dict({k[11:]: v for k, v in w.items() if k.startswith("actor_mean.")})
st = np.load(Path(path).with_name("obs_rms.npz"))
c = st["count"][:, None]  # CPU runs keep one normaliser per env; pooled as in eval_policy.py
mu = (c * st["mean"]).sum(0) / c.sum()
var = torch.tensor((c * (st["var"] + (st["mean"] - mu) ** 2)).sum(0) / c.sum(), dtype=torch.float32)
mean = torch.tensor(mu, dtype=torch.float32)


def repair(m, geoms):
    for b in {int(m.geom_bodyid[g]) for g in geoms}:
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.body_iquat[b])
        R = R.reshape(3, 3)
        lo, hi = {}, {}
        for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            Rg = Rg.reshape(3, 3)
            aabb = m.geom_aabb[g].ravel()
            c = R.T @ (m.geom_pos[g] + Rg @ aabb[:3] - m.body_ipos[b])
            h = np.abs(R.T @ Rg) @ aabb[3:]
            lo[g], hi[g] = c - h, c + h
        a, b1 = np.min(list(lo.values()), 0), np.max(list(hi.values()), 0)
        for k in range(m.body_bvhadr[b], m.body_bvhadr[b] + m.body_bvhnum[b]):
            g = int(m.bvh_nodeid[k])
            l, u = (a, b1) if g < 0 else (lo[g], hi[g])
            m.bvh_aabb[k] = np.concatenate([(l + u) / 2, (u - l) / 2])


env = TaskEnv(task=task, conditioning="contact_fk")
m, d = env.model, env.data
arm = [g for g in range(m.ngeom) if env.geom_group[g] >= 0 and m.geom_contype[g]]
original = m.bvh_aabb.copy()
print("compiled", {m.geom(g).name: (m.geom_size[g].round(4).tolist(), m.geom_contype[g], m.geom_conaffinity[g]) for g in env.family_geoms})
fromto = np.zeros(6)
outcome, length, missed, depth, width = np.full(n, 2), np.full(n, 250), np.zeros(n, int), np.zeros(n), np.zeros(n)
for i in range(n):
    m.bvh_aabb[:] = original
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    obs, _ = env.reset(seed=base + i)  # reset always runs unrepaired, so the starts are identical in every mode
    width[i] = m.geom_size[env.family_geoms[0]][0]
    if mode == "bvh":
        repair(m, env.family_geoms)
    if mode == "nomid":
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    for t in range(250):
        with torch.no_grad():
            x = ((torch.tensor(obs)[None] - mean) / torch.sqrt(var + 1e-8)).clamp(-10, 10).float()
            a = actor(x)[0].clamp(-1, 1).numpy()
        obs, _, term, _, info = env.step(a)
        con = {frozenset(map(int, p)) for p in d.contact.geom[:d.ncon]}
        for g in env.family_geoms:
            for k in arm:
                dist = mujoco.mj_geomDistance(m, d, k, g, 0.05, fromto)
                if dist < -0.001 and frozenset((k, g)) not in con:
                    missed[i] += 1
                    depth[i] = max(depth[i], -dist)
        if term:
            outcome[i], length[i] = (0 if info["task/success"] else 1), t + 1
            break
np.savez(out, outcome=outcome, length=length, missed=missed, depth=depth, width=width)
