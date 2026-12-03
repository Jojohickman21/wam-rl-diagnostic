"""Where does s2k's push go on T0, as-is vs reflected? (decisions/2026-12-02-t0-curvature.md)

At every physics substep with forearm-door contact (force-weighted, then averaged per control step): a frame at the contact (n into the door, t along the door toward the
hinge, z up). Commanded motion = the arm contact point's Jacobian times the joint lead (target - position); actual
motion = the contact point's velocity; slip = actual minus the door surface's velocity at that point.

    python scripts/t0_decompose.py <seed> <reflect 0|1> <out.npz>
"""
import sys

import mujoco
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
env = ip.InterfaceEnv(task="T0", conditioning="contact_fk")
m, d, g0, j = env.model, env.data, env.mover_geoms[0], env.joint_ids[0]
wrench, rows, logs = np.zeros(6), [], []
jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
real_step, sub = mujoco.mj_step, []


def frame():
    R = d.geom_xmat[g0].reshape(3, 3)
    n = -(R @ np.asarray(env.outward_local))
    tvec = -R[:, 0] * (np.sign(m.geom_pos[g0][0]) or 1)  # toward the hinge
    return np.array([n, tvec, np.cross(n, tvec)])


def stepped(mm, dd, *a):
    real_step(mm, dd, *a)
    if mm is not m or dd is not d:
        return
    F, total, acc = frame(), 0.0, np.zeros(12)
    for k in range(d.ncon):
        c = d.contact[k]
        if g0 in (c.geom1, c.geom2):
            other = c.geom1 if c.geom2 == g0 else c.geom2
            if env.geom_group[other] in (1, 2, 3):
                mujoco.mj_contactForce(m, d, k, wrench)
                mujoco.mj_jac(m, d, jp, None, c.pos, m.geom_bodyid[other])
                mujoco.mj_jac(m, d, jr, None, c.pos, env.mover_body)
                lead = np.zeros(m.nv)
                lead[:7] = d.ctrl - d.qpos[:7]  # the PD's current target error: what the arm is trying to do
                vel = jp @ d.qvel
                acc += wrench[0] * np.concatenate([F @ (jp @ lead), F @ vel, F @ (vel - jr @ d.qvel), [0, 0, 0]])
                total += wrench[0]
    sub.append(np.concatenate([[total], acc / total if total > 0 else np.full(12, np.nan)]))


mujoco.mj_step = stepped
for i in range(ip.SCENES):
    obs, _ = env.reset()
    log = []
    for t in range(250):
        o = obs * sign if reflect else obs
        with torch.no_grad():
            a = actor(torch.tensor(np.clip((o[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32))[None])[0].clamp(-1, 1).numpy()
        sub.clear()
        obs, _, done, _, info = env.step(a * act_sign if reflect else a)
        S = np.array(sub)
        touching = S[:, 0] > 1.0
        if touching.any():
            wts = S[touching, 0]
            log.append(np.concatenate([[1 - env._distance() / env.start_distance, S[:, 0].mean(), touching.mean()],
                                       (S[touching, 1:10] * wts[:, None]).sum(0) / wts.sum()]))
        if done:
            break
    rows.append((info["task/success"], info["task/valid_fraction"], info["task/spill"], float(not done)))
    logs.append(np.array(log, np.float32).reshape(-1, 12))
np.savez_compressed(out, rows=np.array(rows), **{f"e{i}": e for i, e in enumerate(logs)})
