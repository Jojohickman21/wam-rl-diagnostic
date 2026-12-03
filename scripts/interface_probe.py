"""Interface diagnostic, Stage 1: corrupt the contact target a policy or script sees (gates: log.md 2026-11-29).

InterfaceEnv overrides TaskEnv.contact_target, which only the observation (and the scripts) read; reward, physics and
termination never do. Arms: C0 C1 C2 N1 N2 G1 H1 H2 T1h K, and for Stage 2 K2 (N2's bias, 5 degrees of pitch, frozen). G1 and K also set
obs[35:37] to the policy's training mean. A 43-input policy (Stage 2) gets the observation without 28, 35 and 36.

    python scripts/interface_probe.py <arm> <task> <out.npz> policy <exp> <seed> [evalstarts] [stop]
    python scripts/interface_probe.py <arm> <task> <out.npz> script <direct|staged2> [stop]

`stop` gives family F a physical stop at its goal. `evalstarts` uses eval_policy.py's 50,000-series starts (the V1 check) instead of the paired scenes.
"""
import glob
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import wam.tasks as tasks  # noqa: E402

BASE, SCENES = 9_500_000, 200
NOISE = {"N1": (0.01, 5.0), "N2": (0.03, 10.0), "K": (0.01, 5.0), "K2": (0.03, 10.0)}
OCCLUSION = 0.05  # m of surface clearance between links 4-6 and the mover


def yawed(v, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


class InterfaceEnv(tasks.TaskEnv):
    arm, scenes = "C0", True  # scenes: reset i is scene BASE + i, whatever seed is asked for

    def __init__(self, *, goal_stop=False, **kwargs):
        super().__init__(goal_stop=goal_stop, **kwargs)
        self.scene, self.held, self.other = -1, None, None

    def reset(self, *, seed=None, options=None):
        self.scene += 1
        if self.scenes:
            seed = BASE + self.scene
        if self.arm == "C1":
            other = tasks.TaskEnv(task=self.task, conditioning="contact_fk")
            other.reset(seed=BASE + (self.scene + SCENES // 2) % SCENES)
            self.other = other.contact_target()
        rng = np.random.default_rng([self.scene, 77])
        size, yaw = NOISE.get(self.arm, (0.0, 0.0))
        v = rng.normal(size=3)
        self.offset, self.yaw = size * v / np.linalg.norm(v), yaw * rng.choice([-1.0, 1.0])
        self.pitch = np.radians(5.0) * rng.choice([-1.0, 1.0])
        self.held = None
        return super().reset(seed=seed, options=options)

    def seen(self):
        """What the arm's perception would report now, before any freezing."""
        if self.arm == "T1h":
            rot, outward = self.data.geom_xmat[self.mover_geoms[0]].reshape(3, 3), np.asarray(self.outward_local)
            half = self.model.geom_size[self.mover_geoms[0]]
            return self.data.geom_xpos[self.mover_geoms[0]] + rot @ (half * outward), -(rot @ outward)
        target, direction = super().contact_target()
        if self.arm in NOISE:
            target, direction = target + self.offset, yawed(direction, self.yaw)
        if self.arm in ("C2", "K2"):
            angle = np.radians(1.0) if self.arm == "C2" else self.pitch
            direction = np.cos(angle) * direction + np.sin(angle) * np.array([0.0, 0.0, 1.0])
        return target, direction

    def contact_target(self):
        if self.arm == "C1":
            return self.other
        if self.held is None:
            now = self.seen()
            if self.arm == "H1" or (self.arm in ("H2", "K", "K2") and self._link_distance() < OCCLUSION):
                self.held = now
            return now
        return self.held


def normaliser(exp, seed):
    path = sorted(glob.glob(f"runs/WamFamilyContactFK-v0__{exp}__{seed}__*/{exp}.cleanrl_model"))[-1]
    st = np.load(Path(path).with_name("obs_rms.npz"))
    w = st["count"][:, None]
    mean = (w * st["mean"]).sum(0) / w.sum()
    return path, mean, (w * (st["var"] + (st["mean"] - mean) ** 2)).sum(0) / w.sum()


def run_policy(arm, task, exp, seed, evalstarts):
    import torch
    import torch.nn as nn
    path, mean, var = normaliser(exp, seed)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    n = weights["actor_mean.0.weight"].shape[1]
    keep = [i for i in range(46) if n == 46 or i not in (28, 35, 36)]
    actor = nn.Sequential(nn.Linear(n, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 4))
    actor.load_state_dict({k[11:]: v for k, v in weights.items() if k.startswith("actor_mean.")})

    def act(obs):
        obs = obs[keep]
        if arm in ("G1", "K") and n == 46:
            obs = obs.copy()
            obs[35:37] = mean[35:37]
        x = np.clip((obs - mean) / np.sqrt(var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            return np.clip(actor(torch.tensor(x)[None])[0].numpy(), -1, 1)

    InterfaceEnv.arm, InterfaceEnv.scenes = arm, not evalstarts
    env, rows = InterfaceEnv(task=task, conditioning="contact_fk", goal_stop="stop" in sys.argv), []
    for i in range(SCENES):
        obs, _ = env.reset(seed=50_000 + seed if evalstarts and i == 0 else None)
        for t in range(250):
            obs, _, done, _, info = env.step(act(obs))
            if done:
                break
        overshoot = 0.0
        if task == "F" and info["task/success"] and not evalstarts:
            sign = np.sign(env.goal[0])
            for _ in range(25):
                obs, *_ = env.step(act(obs))
                overshoot = max(overshoot, float(sign * (env.data.qpos[env.qpos_adr[0]] - env.goal[0])))
        rows.append((info["task/success"], info["task/valid_fraction"], info["task/spill"], float(not done), overshoot,
                     info.get("task/contact_share", np.nan)))
    return np.array(rows)


def run_script(arm, task, mode):
    InterfaceEnv.arm = arm
    InterfaceEnv.__init__.__kwdefaults__["goal_stop"] = "stop" in sys.argv
    tasks.TaskEnv, original = InterfaceEnv, tasks.TaskEnv
    if arm == "C1":  # InterfaceEnv.reset builds plain TaskEnvs for the other scene's target
        InterfaceEnv.reset.__globals__["tasks"] = type("T", (), {"TaskEnv": original})
    tmp = f"/tmp/iface_{arm}_{task}_{mode}.npy"
    sys.argv = ["scripted_baseline.py", task, "1", str(SCENES), "0.5", mode, tmp]
    runpy.run_path("scripts/scripted_baseline.py", run_name="__main__")
    return np.load(tmp)[:, [0, 1, 2, 3, 4]]


if __name__ == "__main__":
    arm, task, out, kind = sys.argv[1:5]
    rows = (run_policy(arm, task, sys.argv[5], int(sys.argv[6]), "evalstarts" in sys.argv) if kind == "policy"
            else run_script(arm, task, sys.argv[5]))
    np.savez(out, rows=rows)
