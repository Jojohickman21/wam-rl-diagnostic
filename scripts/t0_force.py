"""T0 with the push force made independent of where the door is pushed (decisions/2026-12-01-t0-generalization.md).

    python scripts/t0_force.py <T0|H> <one|cf|cfmin> <seed> <out.npz>

`one` forces the scale to 1 and must reproduce the scored run.
"""
import sys

import mujoco
import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import interface_probe as ip  # noqa: E402

task, mode, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
real_step, wrench, live, traces = mujoco.mj_step, np.zeros(6), {}, []


def contact_distance(env, m, d):
    """Force-weighted distance from the hinge axis of the arm-door contacts, and the door's fraction along (or None)."""
    g0, j, w, rr, al = env.mover_geoms[0], env.joint_ids[0], 0.0, 0.0, 0.0
    for k in range(d.ncon):
        c = d.contact[k]
        if g0 in (c.geom1, c.geom2):
            other = c.geom1 if c.geom2 == g0 else c.geom2
            if env.geom_group[other] >= 0:
                mujoco.mj_contactForce(m, d, k, wrench)
                offset = c.pos - d.xanchor[j]
                r = np.linalg.norm(np.cross(d.xaxis[j], offset))
                local = d.geom_xmat[g0].reshape(3, 3).T @ (c.pos - d.geom_xpos[g0])
                along = (local[0] * (np.sign(m.geom_pos[g0][0]) or 1) + m.geom_size[g0][0]) / (2 * m.geom_size[g0][0])
                w, rr, al = w + wrench[0], rr + wrench[0] * r, al + wrench[0] * along
    return (rr / w, al / w) if w > 1e-9 else None


def stepped(m, d, *a):
    env = live.get("env")
    if env is not None and m is env.model and d is env.data:
        dof, f, b = env.qvel_adr[0], live["f"], live["b"]
        hit = contact_distance(env, m, d)
        x = 1.0
        if hit is not None and mode != "one":
            x = hit[0] / (2 / 3 * 2 * m.geom_size[env.mover_geoms[0]][0])
            x = min(x, 1.0) if mode == "cfmin" else x
        m.dof_frictionloss[dof], m.dof_damping[dof] = f * x, b * x * x
        if hit is not None and live["episode"] is not None:
            live["episode"].append((1 - env._distance() / env.start_distance, hit[0], hit[1], f * x / max(hit[0], 1e-9), x))
    real_step(m, d, *a)


mujoco.mj_step = stepped


class Env(ip.InterfaceEnv):
    def reset(self, **kwargs):
        if "f" in live:
            self.model.dof_frictionloss[self.qvel_adr[0]], self.model.dof_damping[self.qvel_adr[0]] = live["f"], live["b"]
            if live["episode"] is not None:
                traces.append(np.array(live["episode"] or np.full((1, 5), np.nan)))
        live["env"] = None  # the settle keeps normal resistance
        result = super().reset(**kwargs)
        live.update(env=self, f=float(self.model.dof_frictionloss[self.qvel_adr[0]]),
                    b=float(self.model.dof_damping[self.qvel_adr[0]]), episode=[])
        return result


ip.InterfaceEnv = Env
rows = ip.run_policy("K", task, "s2k", seed, False)
traces.append(np.array(live["episode"] or np.full((1, 5), np.nan)))


def at(tr, p):
    k = tr[:, 0] >= p
    return tr[np.argmax(k), 2] if k.any() else np.nan


along = np.array([[at(tr, p) for p in (0.0, 0.3, 0.6, 0.8)] + [tr[-1, 2]] for tr in traces])
everything = np.concatenate(traces)
np.savez(out, rows=rows, along=along, force=np.nanpercentile(everything[:, 3], (1, 50, 99)), scale=np.nanpercentile(everything[:, 4], (1, 5, 50, 95, 99)))
