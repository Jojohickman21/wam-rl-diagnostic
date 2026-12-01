"""Where along a hinged door the arm pushes, over the push (log.md 2026-11-30, T0 diagnosis).

Force-weighted contact position along the door (0 hinge, 1 free edge) at first contact and as progress passes 30/60/80%,
for successes and timeouts, plus whether the arm ever pushes inside the hinge quarter.

    python scripts/t0_contact.py <H|T0> <arm> <exp> <seed> <out.npz>
"""
import sys

task, arm, exp, seed, out = sys.argv[1:6]
exec(open("scripts/t0_trace.py").read().split("trace, outcome =")[0])
import mujoco  # noqa: E402

fw, rows = np.zeros(6), []
for i in range(ip.SCENES):
    obs, _ = env.reset()
    track = []
    start = (env.cabinet_yaw, env.model.geom_size[env.mover_geoms[0]][0])
    for t in range(250):
        x = np.clip((obs[keep] - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            a = actor(torch.tensor(x)[None])[0].clamp(-1, 1).numpy()
        obs, _, done, _, info = env.step(a)
        m, d, g0 = env.model, env.data, env.mover_geoms[0]
        w, pos = 0.0, 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            if g0 in (c.geom1, c.geom2):
                other = c.geom1 if c.geom2 == g0 else c.geom2
                if env.geom_group[other] >= 0:
                    mujoco.mj_contactForce(m, d, k, fw)
                    local = d.geom_xmat[g0].reshape(3, 3).T @ (c.pos - d.geom_xpos[g0])
                    along = (local[0] * (np.sign(m.geom_pos[g0][0]) or 1) + m.geom_size[g0][0]) / (2 * m.geom_size[g0][0])
                    w, pos = w + fw[0], pos + fw[0] * along
        if w > 1.0:
            track.append((1 - env._distance() / env.start_distance, pos / w))
        if done:
            break
    T = np.array(track) if track else np.full((1, 2), np.nan)
    at = [T[np.argmax(T[:, 0] >= p), 1] if (T[:, 0] >= p).any() else np.nan for p in (0.0, 0.3, 0.6, 0.8)]
    rows.append([info["task/success"], info["task/spill"], *at, T[-1, 1], *start])
np.savez(out, rows=np.array(rows))
