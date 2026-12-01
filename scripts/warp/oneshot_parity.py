"""The Stage 2 interface in Warp against scripts/interface_probe.py in C: same scenes, same corruption, same actions.

Each scene runs in C (InterfaceEnv, arm K2, stop on F) and one Warp world given C's offset, yaw and pitch; both take C's
actions (the scripted approach's direction, as a joint-space push toward the target). Compares the 43 numbers until the
first contact plus the freeze step, and the stop's joint range.

    python scripts/warp/oneshot_parity.py <task> [scenes]
"""
import sys

import mujoco
import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import interface_probe as ip  # noqa: E402
from wam import warp_env  # noqa: E402

task, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40
ip.InterfaceEnv.arm = "K2"
c = ip.InterfaceEnv(task=task, conditioning="contact_fk", goal_stop=True)
pool = warp_env.start_pool(n, seed=ip.BASE, task=task)
w = warp_env.WarpFamilyEnv(n, pool, device="cpu", task=task, goal_stop=True, oneshot="freeze")
real, first = torch.randint, [True]
torch.randint = lambda *a, **k: torch.arange(n) if first[0] else real(*a, **k)
w.reset()
first[0] = False
cobs, acts, froze, contact, stops, length = [], [], [], [], [], []
for i in range(n):
    obs, _ = c.reset()
    w.offset[i], w.yaw[i], w.pitch[i] = torch.tensor(c.offset), float(np.radians(c.yaw)), float(c.pitch)
    stops.append(c.model.jnt_range[c.joint_ids[0]].copy())
    o, a_, f, k = [obs], [], 0 if c.held else None, None
    for t in range(60):
        target, direction = ip.tasks.TaskEnv.contact_target(c)
        jac = np.zeros((3, c.model.nv))
        mujoco.mj_jac(c.model, c.data, jac, None, c.data.geom_xpos[c.forearm_geom], int(c.model.geom_bodyid[c.forearm_geom]))
        a = np.clip(25 * jac[:, :4].T @ (target - c.data.geom_xpos[c.forearm_geom]), -1, 1).astype(np.float32)
        obs, _, done, _, info = c.step(a)
        o.append(obs), a_.append(a)
        if c.held and f is None:
            f = t + 1
        if k is None and sum(info[f"force/door_{g}"] for g in ("link4", "link5", "link6", "ee", "upper")) > 0:
            k = t + 1
        if done:
            break
    cobs.append(o), acts.append(a_), froze.append(f), contact.append(k), length.append(len(a_))
ranges = w.jnt_range[:, w.ids["task_j"]].numpy().copy()  # before any world resets to another scene
w.held[:] = False  # reset() already froze worlds using the random bias; redo it with C's
err, wfroze = [], [None] * n
obs = w._obs()
for i in range(n):
    err.append(np.abs(obs[i].numpy() - np.asarray(cobs[i][0])[warp_env.ONESHOT_OBS]))
    wfroze[i] = 0 if w.held[i] else None
for t in range(60):
    act = torch.tensor(np.array([acts[i][t] if t < length[i] else np.zeros(4) for i in range(n)]), dtype=torch.float32)
    obs, _, term, trunc, _ = w.step(act)
    for i in range(n):
        if t < length[i]:
            if term[i] or trunc[i]:  # reset to another scene: no longer comparable
                if froze[i] == t + 1:
                    froze[i] = None  # C froze on the very step that ended the episode
                length[i] = 0
                continue
            if wfroze[i] is None and bool(w.held[i]):
                wfroze[i] = t + 1
            if not term[i] and (contact[i] is None or t + 1 < contact[i]):
                err.append(np.abs(obs[i].numpy() - np.asarray(cobs[i][t + 1])[warp_env.ONESHOT_OBS]))
err = np.array(err)
target_block = [warp_env.ONESHOT_OBS.index(i) for i in range(29, 35)]
print(task, "states", len(err), "| interface block |d| p99 %.1e max %.1e" % (np.quantile(err[:, target_block], 0.99), err[:, target_block].max()),
      "| all but qvel p99 %.1e" % np.quantile(np.delete(err, range(7, 14), 1), 0.99))
diff = [abs(a - b) for a, b in zip(froze, wfroze) if a is not None and b is not None]
print("   freeze step: both froze", len(diff), "same step", sum(d == 0 for d in diff), "within 1", sum(d <= 1 for d in diff),
      "| only one engine froze", sum((a is None) != (b is None) for a, b in zip(froze, wfroze)))
print("   joint range |d| max %.1e" % np.abs(np.array(stops) - ranges).max() if task == "F" else "")
