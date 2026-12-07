"""Regression and physics checks.

golden.npz was recorded by the code at tag `pre-simplify` (e66b55d) with MuJoCo 4.0.1, running the loops below through
its TaskEnv(conditioning="contact_fk", goal_stop=True) and WarpFamilyEnv(oneshot="freeze"). The simplified code must
reproduce it bit for bit; on another MuJoCo version the golden tests skip.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from wam import env as env_module
from wam.env import LINK5, OBS_SIZE, SCENE, START_TILT, TASKS, Env, TaskName

GOLDEN = np.load(Path(__file__).with_name("golden.npz"))
same_mujoco = pytest.mark.skipif(str(GOLDEN["mujoco_version"]) != mujoco.__version__, reason="golden is MuJoCo 4.0.1")


@same_mujoco
@pytest.mark.parametrize("task", list(TASKS))
def test_c_env_reproduces_golden_random_rollouts(task: TaskName) -> None:
    env = Env(task)
    for ep in range(3):
        rng = np.random.default_rng(ep)
        obs, rows, rewards = [env.reset(seed=ep)], [], []
        for _ in range(250):
            o, r, terminated, info = env.step(rng.uniform(-1, 1, 4))
            obs.append(o)
            rewards.append((r, terminated))
            rows.append([info.success, info.valid_fraction, info.spill, info.distance_norm, info.forces[LINK5],
                         info.forces[SCENE]])
            if terminated:
                break
        np.testing.assert_array_equal(np.array(obs), GOLDEN[f"c/{task}/{ep}/obs"])
        np.testing.assert_array_equal(np.array(rewards, float), GOLDEN[f"c/{task}/{ep}/rew"])
        np.testing.assert_array_equal(np.array(rows, float), GOLDEN[f"c/{task}/{ep}/info"])


@same_mujoco
@pytest.mark.parametrize("task", ["F", "H"])
def test_warp_env_reproduces_golden_rollouts(task: TaskName) -> None:
    torch = pytest.importorskip("torch")
    warp_env = pytest.importorskip("wam.warp_env")
    pool = warp_env.start_pool(6, seed=123, task=task)
    for key, value in pool.items():
        np.testing.assert_array_equal(value, GOLDEN[f"pool/{task}/{key}"])
    env = warp_env.WarpEnv(4, pool, task, interface="freeze", device="cpu", seed=5)
    g = torch.Generator().manual_seed(0)
    env.reset()
    rows = []
    for _ in range(300):
        s = env.step(torch.rand(4, 4, generator=g) * 2 - 1)
        rows.append(torch.cat([s.obs, s.reward[:, None], s.terminated[:, None], s.truncated[:, None]], 1).numpy())
    np.testing.assert_array_equal(np.array(rows), GOLDEN[f"warp/{task}"])


@pytest.mark.parametrize("task", list(TASKS))
def test_reset_is_level_out_of_contact_and_observed(task: TaskName) -> None:
    env = Env(task)
    for seed in range(5):
        obs = env.reset(seed=seed)
        assert obs.shape == (OBS_SIZE,) and np.all(np.isfinite(obs))
        assert env.plate_tilt() < START_TILT + np.radians(1.0)  # after the settle
        assert not env.spilled()


def _family_pairs(env: Env, data: mujoco.MjData) -> set[frozenset[int]]:
    pairs = {frozenset(map(int, p)) for p in data.contact.geom[:data.ncon]}
    return {p for p in pairs if p & set(env.family_geoms)}


@pytest.mark.parametrize("task", ["F", "H"])
def test_resized_objects_are_solid(task: TaskName) -> None:
    """Arms thrown at redrawn objects: every contact found without BVH culling is also found with it (the v2 bug)."""
    env = Env(task)
    m, rng, hits = env.model, np.random.default_rng(0), 0
    data = mujoco.MjData(m)
    flag = int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    for seed in range(25):
        env.reset(seed=seed)
        for _ in range(200):
            data.qpos[:] = env.data.qpos
            data.qpos[:7] = rng.uniform(np.maximum(env.ctrl_lo, -np.pi), np.minimum(env.ctrl_hi, np.pi))
            m.opt.disableflags |= flag
            mujoco.mj_forward(m, data)
            full = _family_pairs(env, data)
            m.opt.disableflags &= ~flag
            mujoco.mj_forward(m, data)
            assert _family_pairs(env, data) == full
            hits += bool(full)
    assert hits > 100


@pytest.mark.parametrize("task", ["F", "H"])
def test_pushing_never_penetrates_without_a_contact(task: TaskName) -> None:
    env = Env(task)
    m, d = env.model, env.data
    arm = [g for g in range(m.ngeom) if env.geom_group[g] >= 0 and m.geom_contype[g]]
    fromto, jac = np.zeros(6), np.zeros((3, m.nv))
    for seed in range(40):
        env.reset(seed=seed)
        noise = np.random.default_rng(seed)
        for _ in range(60):
            target, _ = env.contact_target()
            point = d.geom_xpos[env.forearm_geom]
            mujoco.mj_jac(m, d, jac, None, point, int(m.geom_bodyid[env.forearm_geom]))
            _, _, terminated, info = env.step(np.clip(40 * jac[:, :4].T @ (target - point) + noise.normal(0, 0.3, 4), -1, 1))
            assert info.penetration < 0.005
            mujoco.mj_forward(m, d)  # contacts of the state that geom positions describe
            found = {frozenset(map(int, p)) for p in d.contact.geom[:d.ncon]}
            for g in env.family_geoms:
                for k in arm:
                    if mujoco.mj_geomDistance(m, d, k, g, 0.02, fromto) < -0.001:
                        assert frozenset((k, g)) in found
            if terminated:
                break


@pytest.mark.parametrize("task", ["F", "H"])
def test_resized_model_matches_one_compiled_at_that_size(task: TaskName) -> None:
    env = Env(task)
    m, b = env.model, env.mover_body
    names = ("body_mass", "body_inertia", "body_ipos", "dof_invweight0", "body_invweight0")
    fixed = {name: getattr(m, name).copy() for name in names}
    rot = np.zeros(9)

    def inertia(model: mujoco.MjModel) -> env_module.Array:
        mujoco.mju_quat2Mat(rot, model.body_iquat[b])
        r = rot.reshape(3, 3)
        return r @ np.diag(model.body_inertia[b]) @ r.T

    for seed in range(20):
        env.reset(seed=seed)
        spec = mujoco.MjSpec.from_file(str(env_module.ASSETS / env.task.scene))
        env_module.add_tray_object(spec)
        for g in env.family_geoms:
            geom = spec.geom(m.geom(g).name)
            geom.size, geom.pos = m.geom_size[g], m.geom_pos[g]
        spec.joint(env.task.joint).axis = m.jnt_axis[env.joint]
        fresh = spec.compile()
        assert m.body_mass[b] == fresh.body_mass[b]
        np.testing.assert_allclose(m.body_ipos[b], fresh.body_ipos[b], atol=1e-6)
        np.testing.assert_allclose(inertia(m), inertia(fresh), atol=1e-6)
        np.testing.assert_allclose(m.dof_invweight0[env.vadr], fresh.dof_invweight0[env.vadr], rtol=1e-6)
        np.testing.assert_allclose(m.body_invweight0[b], fresh.body_invweight0[b], rtol=1e-6)
        for name, before in fixed.items():
            others = [i for i in range(len(before)) if i != (env.vadr if name == "dof_invweight0" else b)]
            np.testing.assert_allclose(getattr(m, name)[others], before[others], rtol=1e-9, atol=1e-12)


def test_goal_stop_holds_the_box_at_its_goal() -> None:
    env = Env("F")
    for seed in range(5):
        env.reset(seed=seed)
        worst = 0.0
        for _ in range(500):
            env.data.qfrc_applied[env.vadr] = 150.0
            mujoco.mj_step(env.model, env.data)
            worst = max(worst, env.data.qpos[env.qadr] - env.goal)
        env.data.qfrc_applied[env.vadr] = 0.0
        assert -0.001 < worst < 0.02
