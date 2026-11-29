"""How far the tray object slides on a level plate, and whether plate acceleration explains it (log.md 2026-11-29).

Mean action, C engine, env v3. Samples every 1 ms physics step. Slip is the object's in-plate
displacement from its start. Required friction is |a_t| / a_n of the plate's specific force (g - a), which is zero when the plate normal is
aligned with it. Acceleration is differenced over 10 ms.

    python scripts/warp/slip_probe.py <task> <seed> <n> <out.npz> [exp] [env kwarg=value ...]
"""
import sys

import mujoco
import numpy as np

task, seed, episodes, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
exp = sys.argv[5] if len(sys.argv) > 5 else "w2bh"
kwargs = {k: float(v) for k, v in (arg.split("=") for arg in sys.argv[6:])}
sys.argv = ["probe", "bvh", task, seed, "1", out, "9000000", exp]
exec(open("scripts/warp/bvh_probe.py").read().split("env = TaskEnv")[0])  # policy loading
n = episodes
env = TaskEnv(task=task, conditioning="contact_fk", **kwargs)
m, d = env.model, env.data
step, rows = mujoco.mj_step, []
log, wrench = [], np.zeros(6)


def traced(model, data, *a):
    step(model, data, *a)
    R = data.geom_xmat[env.plate_geom].reshape(3, 3)
    up = R[:, 2] * np.sign(R[2, 2])
    off = data.geom_xpos[env.object_geom] - data.geom_xpos[env.plate_geom]
    touch = any(data.contact.geom[k][0] in env.mover_geoms or data.contact.geom[k][1] in env.mover_geoms for k in range(data.ncon))
    fn = 0.0
    for k in range(data.ncon):
        if {*map(int, data.contact.geom[k])} == {env.object_geom, env.plate_geom}:
            mujoco.mj_contactForce(model, data, k, wrench)
            fn += wrench[0]
    log.append(np.concatenate([data.geom_xpos[env.plate_geom], up, R.T @ off, [touch, fn]]))


for i in range(n):
    obs, _ = env.reset(seed=9_000_000 + i)
    log.clear()
    mujoco.mj_step = traced
    for t in range(250):
        with torch.no_grad():
            a = actor(((torch.tensor(obs)[None] - mean) / torch.sqrt(var + 1e-8)).clamp(-10, 10).float())[0].clamp(-1, 1).numpy()
        obs, _, term, _, info = env.step(a)
        if term:
            break
    mujoco.mj_step = step
    L = np.array(log)
    p, up, rel, touch = L[:, :3], L[:, 3:6], L[:, 6:8], L[:, 9] > 0
    slip = np.linalg.norm(rel - rel[0], axis=1)
    h, dt = 10, m.opt.timestep
    acc = np.zeros_like(p)
    acc[h:-h] = (p[2 * h:] - 2 * p[h:-h] + p[:-2 * h]) / (h * dt) ** 2
    f = acc + [0, 0, 9.81]
    fn = (f * up).sum(1)
    req = np.linalg.norm(f - fn[:, None] * up, axis=1) / np.maximum(fn, 1e-6)
    mu = m.geom_friction[env.object_geom, 0]
    first = int(np.argmax(touch)) if touch.any() else len(L)
    v = np.r_[0, np.linalg.norm(np.diff(rel, axis=0), axis=1)]
    speed = np.linalg.norm(np.diff(p, axis=0), axis=1).max() / dt
    horiz = np.linalg.norm(acc[:, :2], axis=1)
    lead = np.degrees(np.arctan2(horiz, acc[:, 2] + 9.81))
    rows.append([info["task/success"], slip.max(), slip[-1], v.sum(), v[:first].sum(), np.percentile(req, 95), mu, (req > mu).mean(),
                 np.percentile(lead, 95), lead.max(), np.degrees(np.arccos(np.clip(up[:, 2], -1, 1))).max(), first, speed,
                 np.linalg.norm(rel, axis=1).max(), v[:first][req[:first] > mu].sum(), v[req > mu].sum(), len(L),
                 (L[:, 10] > 3 * 0.2 * 9.81).mean(), np.percentile(horiz, 95), info["task/spill"], info["task/valid_fraction"]])
np.savez(out, rows=np.array(rows, float))
