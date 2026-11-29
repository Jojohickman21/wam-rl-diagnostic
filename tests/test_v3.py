import mujoco
import numpy as np
import pytest

from wam.tasks import TaskEnv


def pairs(data):
    return {frozenset(map(int, p)) for p in data.contact.geom[: data.ncon]}


def family_pairs(env, data):
    return {p for p in pairs(data) if p & set(env.family_geoms)}


@pytest.mark.parametrize("task", ["F", "H"])
def test_resized_objects_are_solid(task):
    """Arms thrown at redrawn objects: every contact found without BVH culling is also found with it."""
    env = TaskEnv(task=task, conditioning="contact_fk")
    m, rng, hits = env.model, np.random.default_rng(0), 0
    data = mujoco.MjData(m)
    flag = int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    for seed in range(25):
        env.reset(seed=seed)
        for _ in range(200):
            data.qpos[:] = env.data.qpos
            data.qpos[:7] = rng.uniform(np.maximum(env.ctrl_range[:, 0], -np.pi), np.minimum(env.ctrl_range[:, 1], np.pi))
            m.opt.disableflags |= flag
            mujoco.mj_forward(m, data)
            full = family_pairs(env, data)
            m.opt.disableflags &= ~flag
            mujoco.mj_forward(m, data)
            assert family_pairs(env, data) == full
            hits += bool(full)
    assert hits > 100


@pytest.mark.parametrize("task", ["F", "H"])
def test_no_penetration_without_contact(task):
    env = TaskEnv(task=task, conditioning="contact_fk")
    m, d = env.model, env.data
    arm = [g for g in range(m.ngeom) if env.geom_group[g] >= 0 and m.geom_contype[g]]
    fromto = np.zeros(6)
    for seed in range(40):
        env.reset(seed=seed)
        u = np.random.default_rng(seed)
        for _ in range(60):
            target, _ = env.contact_target()
            jac = np.zeros((3, m.nv))
            point = d.geom_xpos[env.forearm_geom]
            mujoco.mj_jac(m, d, jac, None, point, int(m.geom_bodyid[env.forearm_geom]))
            a = np.clip(40 * jac[:, :4].T @ (target - point) + u.normal(0, 0.3, 4), -1, 1)
            _, _, terminated, _, _ = env.step(a)
            mujoco.mj_forward(m, d)  # contacts of the state that geom positions describe
            found = pairs(d)
            for g in env.family_geoms:
                for k in arm:
                    if mujoco.mj_geomDistance(m, d, k, g, 0.02, fromto) < -0.001:
                        assert frozenset((k, g)) in found
            if terminated:
                break


@pytest.mark.parametrize("task", ["F", "T0"])
def test_ramp_targets(task, monkeypatch):
    env = TaskEnv(task=task, conditioning="contact_fk", ramp_targets=True)
    env.reset(seed=3)
    step, seen = mujoco.mj_step, []

    def record(model, data):
        seen.append(data.ctrl.copy())
        step(model, data)

    monkeypatch.setattr(mujoco, "mj_step", record)
    rng = np.random.default_rng(0)
    for _ in range(30):
        before = env.q_target.copy()
        seen.clear()
        env.step(rng.uniform(-1, 1, 4))
        line = before + np.arange(1, 21)[:, None] / 20 * (env.q_target - before)
        np.testing.assert_allclose(np.array(seen), line, atol=1e-12)
        np.testing.assert_array_equal(seen[-1], env.q_target)


@pytest.mark.parametrize("task", ["F", "H", "T0"])
def test_accel_penalty_only_changes_the_reward(task):
    off, on = (TaskEnv(task=task, conditioning="contact_fk", accel_weight=w) for w in (0.0, 0.03))
    off.reset(seed=5), on.reset(seed=5)
    rng, total = np.random.default_rng(0), 0.0
    for _ in range(40):
        a, before = rng.uniform(-1, 1, 4), on._object_point_velocity()
        o1, r1, done, _, _ = off.step(a)
        o2, r2, _, _, _ = on.step(a)
        up = on._plate_up()
        accel = (on._object_point_velocity() - before) / 0.02
        expected = 0.03 * np.linalg.norm(accel - (accel @ up) * up) / 9.81
        np.testing.assert_array_equal(o1, o2)
        assert r1 - r2 == pytest.approx(expected, abs=1e-9)
        total += expected
        if done:
            break
    assert total > 0.01
