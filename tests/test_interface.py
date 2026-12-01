import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts")
import interface_probe as ip  # noqa: E402
from wam.tasks import TaskEnv  # noqa: E402


def rollout(env, seed, n=40):
    obs, _ = env.reset(seed=seed)
    rng, out = np.random.default_rng(1), [obs]
    rewards = []
    for _ in range(n):
        target, _ = TaskEnv.contact_target(env)
        obs, r, done, _, _ = env.step(rng.uniform(-1, 1, 4))
        out.append(obs), rewards.append(r)
        if done:
            break
    return np.array(out), np.array(rewards)


@pytest.mark.parametrize("task", ["F", "H", "T0", "T1"])
@pytest.mark.parametrize("arm", ["C0", "C1", "C2", "N1", "N2", "H1", "H2", "T1h", "K"])
def test_only_the_interface_changes(task, arm):
    if arm == "T1h" and task in ("F", "T1"):
        pytest.skip("hinges only")
    ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = arm, True
    plain, rewards = rollout(TaskEnv(task=task, conditioning="contact_fk"), ip.BASE)
    seen, seen_rewards = rollout(ip.InterfaceEnv(task=task, conditioning="contact_fk"), ip.BASE)
    changed = np.flatnonzero(np.any(plain != seen, axis=0))
    np.testing.assert_array_equal(rewards, seen_rewards)
    assert set(changed) <= set(range(29, 35))
    if arm == "C0":
        assert len(changed) == 0
    elif arm not in ("H1", "H2"):  # random actions may not move the object, and then frozen equals live
        assert len(changed) > 0


@pytest.mark.parametrize("task", ["F", "H", "T0", "T1"])
@pytest.mark.parametrize("arm", ["H1", "H2", "K", "N1"])
def test_freezing(arm, task):
    """The object is moved by hand: a frozen arm keeps reporting its old target, a live one follows."""
    ip.InterfaceEnv.arm, ip.InterfaceEnv.scenes = arm, True
    env = ip.InterfaceEnv(task=task, conditioning="contact_fk")
    env.reset()
    if arm in ("H2", "K"):
        while env._link_distance() < ip.OCCLUSION:  # some F starts are already inside the occlusion distance
            env.reset()
        assert env.held is None
        env._link_distance = lambda: 0.04  # inside the occlusion distance
    before = env.contact_target()
    env.data.qpos[env.qpos_adr[0]] += 0.1 * np.sign(env.goal[0] - env.data.qpos[env.qpos_adr[0]])
    ip.tasks.mujoco.mj_kinematics(env.model, env.data)
    after = env.contact_target()
    assert np.array_equal(before[0], after[0]) == (arm != "N1")
