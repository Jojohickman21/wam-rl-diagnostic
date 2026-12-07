"""PPO on the batched Warp env: CleanRL's ppo_continuous_action (fe8d8a0; observation normalisation, return-based reward
scaling clipped at 10, GAE, clipped objective) rewritten for tensors that already live on the device. Each rollout step
covers every world. Truncation at 250 steps is treated as termination, as in CleanRL.

    python scripts/train.py --exp s2k --seed 1 [--tasks F+H --interface freeze --total-timesteps 200000000]

Writes runs/WamFamilyContactFK-v0__<exp>__<seed>__w/: <exp>.cleanrl_model, obs_rms.npz (scripts/evaluate.py reads both)
and progress.csv. Every --save-every iterations the training state goes to ckpt.pt; rerunning the same command resumes
from it with every world starting a fresh episode, and exits at once if the final model exists.
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
from torch import nn

from wam.env import TaskName
from wam.policy import ACT_SIZE, OBS_SIZE, Agent, run_dir
from wam.warp_env import Interface, Step, WarpEnv, concat, start_pool

LEARNING_RATE, GAMMA, GAE_LAMBDA = 3e-4, 0.99, 0.95
NUM_MINIBATCHES, UPDATE_EPOCHS, CLIP, ENT_COEF, VF_COEF, MAX_GRAD_NORM = 4, 5, 0.2, 0.01, 0.5, 0.5
POOL_BASE: dict[TaskName, int] = {"F": 1_000_000, "H": 2_000_000}  # reset seeds disjoint from evaluation scenes


@dataclass(frozen=True)
class Args:
    seed: int
    exp: str
    tasks: tuple[Literal["F", "H"], ...]
    interface: Interface
    total_timesteps: int
    num_envs: int
    num_steps: int
    pool_size: int
    pool_workers: int
    device: str
    save_every: int


def parse() -> Args:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--exp", default="warp")
    p.add_argument("--tasks", default="F+H", help="families joined by '+', worlds split evenly")
    p.add_argument("--interface", choices=["live", "freeze"], default="freeze")
    p.add_argument("--total-timesteps", type=int, default=200_000_000)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--num-steps", type=int, default=32)
    p.add_argument("--pool-size", type=int, default=20_000)
    p.add_argument("--pool-workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--save-every", type=int, default=25)
    a = p.parse_args()
    tasks = tuple(a.tasks.split("+"))
    assert set(tasks) <= {"F", "H"} and a.num_envs % len(tasks) == 0, "tasks from F, H splitting num_envs evenly"
    return Args(a.seed, a.exp, cast(tuple[Literal["F", "H"], ...], tasks), a.interface, a.total_timesteps, a.num_envs,
                a.num_steps, a.pool_size, a.pool_workers, a.device, a.save_every)


class RunningMeanStd:
    """gymnasium's RunningMeanStd on the device (parallel-variance update over a batch)."""

    def __init__(self, shape: tuple[int, ...], device: torch.device) -> None:
        self.mean = torch.zeros(shape, device=device, dtype=torch.float64)
        self.var = torch.ones(shape, device=device, dtype=torch.float64)
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        x = x.double()
        batch_mean, batch_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, total = batch_mean - self.mean, self.count + n
        self.mean = self.mean + delta * n / total
        self.var = (self.var * self.count + batch_var * n + delta ** 2 * self.count * n / total) / total
        self.count = total


def advantages(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor, next_value: torch.Tensor,
               next_done: torch.Tensor) -> torch.Tensor:
    """GAE over a (steps, worlds) rollout; dones[t] says the episode ended before step t."""
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    steps = len(rewards)
    for t in reversed(range(steps)):
        nonterminal = 1.0 - (next_done if t == steps - 1 else dones[t + 1])
        following = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + GAMMA * following * nonterminal - values[t]
        last = delta + GAMMA * GAE_LAMBDA * nonterminal * last
        adv[t] = last
    return adv


def update(agent: Agent, optimizer: torch.optim.Optimizer, obs: torch.Tensor, act: torch.Tensor, logp: torch.Tensor,  # noqa: PLR0917
           adv: torch.Tensor, ret: torch.Tensor, val: torch.Tensor) -> tuple[float, float, float, float]:
    """PPO epochs over the flattened batch; returns the last minibatch's entropy, approximate KL, value and policy loss."""
    batch = len(obs)
    minibatch = batch // NUM_MINIBATCHES
    entropy = approx_kl = v_loss = pg_loss = torch.zeros(())
    for _ in range(UPDATE_EPOCHS):
        perm = torch.randperm(batch, device=obs.device)
        for i in range(0, batch, minibatch):
            mb = perm[i:i + minibatch]
            dist = agent.distribution(obs[mb])
            logratio = dist.log_prob(act[mb]).sum(1) - logp[mb]
            entropy, value = dist.entropy().sum(1), agent.critic(obs[mb]).view(-1)
            ratio = logratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - logratio).mean()
            mb_adv = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)
            pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - CLIP, 1 + CLIP)).mean()
            v_clipped = val[mb] + (value - val[mb]).clamp(-CLIP, CLIP)
            v_loss = 0.5 * torch.max((value - ret[mb]) ** 2, (v_clipped - ret[mb]) ** 2).mean()
            loss = pg_loss - ENT_COEF * entropy.mean() + VF_COEF * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), MAX_GRAD_NORM)
            optimizer.step()
    return float(entropy.mean()), float(approx_kl), float(v_loss), float(pg_loss)


def restore(ckpt: Path, agent: Agent, optimizer: torch.optim.Optimizer, obs_rms: RunningMeanStd,  # noqa: PLR0917
            ret_rms: RunningMeanStd, envs: list[WarpEnv]) -> tuple[int, int]:
    """Load a checkpoint written by main; returns the global step and the next iteration."""
    device = next(agent.parameters()).device
    c = torch.load(ckpt, map_location=device, weights_only=False)
    agent.load_state_dict(c["agent"])
    optimizer.load_state_dict(c["optimizer"])
    obs_rms.mean, obs_rms.var, obs_rms.count = c["obs_rms"]
    ret_rms.mean, ret_rms.var, ret_rms.count = c["ret_rms"]
    torch.set_rng_state(c["rng"].cpu())  # RNG states must be CPU ByteTensors; map_location moved them
    for e, state in zip(envs, c["env_rng"], strict=True):
        e.gen.set_state(state.cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(c["cuda_rng"].cpu())
    print(f"resumed from iteration {c['iteration']} ({c['global_step']:,} steps)", flush=True)
    return c["global_step"], c["iteration"] + 1


def main() -> None:
    args = parse()
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = run_dir(args.exp, args.seed)
    if (run / f"{args.exp}.cleanrl_model").exists():
        print(f"{run} already finished", flush=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    envs: list[WarpEnv] = []
    for k, task in enumerate(args.tasks):
        pool = start_pool(args.pool_size, POOL_BASE[task] + 100_000 * args.seed, task, workers=args.pool_workers,
                          path=run.parent / f"warp_pool_v3m_{task}_{args.pool_size}_{args.seed}.npz")
        envs.append(WarpEnv(args.num_envs // len(args.tasks), pool, task, interface=args.interface,
                            device=args.device, seed=args.seed + 1000 * k))

    def env_step(action: torch.Tensor) -> Step:
        return concat([e.step(a) for e, a in zip(envs, action.split([e.n for e in envs]), strict=True)])

    agent = Agent().to(device)
    optimizer = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=LEARNING_RATE, eps=1e-5)
    obs_rms, ret_rms = RunningMeanStd((OBS_SIZE,), device), RunningMeanStd((), device)
    n, steps = args.num_envs, args.num_steps
    returns = torch.zeros(n, device=device, dtype=torch.float64)

    def normalize(o: torch.Tensor) -> torch.Tensor:
        obs_rms.update(o)
        return ((o - obs_rms.mean.float()) / torch.sqrt(obs_rms.var.float() + 1e-8)).clamp(-10, 10)

    def scale_reward(r: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        nonlocal returns
        returns = returns * GAMMA + r.double()
        ret_rms.update(returns)
        returns = returns * (~done)
        return (r / torch.sqrt(ret_rms.var.float() + 1e-8)).clamp(-10, 10)

    batch = n * steps
    iterations = args.total_timesteps // batch
    obs_buf = torch.zeros(steps, n, OBS_SIZE, device=device)
    act_buf = torch.zeros(steps, n, ACT_SIZE, device=device)
    logp_buf, rew_buf, done_buf, val_buf = (torch.zeros(steps, n, device=device) for _ in range(4))

    ckpt = run / "ckpt.pt"
    global_step, first = restore(ckpt, agent, optimizer, obs_rms, ret_rms, envs) if ckpt.exists() else (0, 1)
    next_obs = normalize(torch.cat([e.reset() for e in envs]))
    next_done = torch.zeros(n, device=device)
    new_log = first == 1 or not (run / "progress.csv").exists()
    progress = (run / "progress.csv").open("w" if new_log else "a", newline="")
    log = csv.writer(progress)
    if new_log:
        log.writerow(["iteration", "global_step", "sps", "episodes", "success", "spill", "timeout", "valid_fraction",
                      "entropy", "approx_kl", "value_loss", "policy_loss", "nonfinite"]
                     + [f"success_{t}" for t in args.tasks])
    start, start_step = time.time(), global_step
    per_task = n // len(args.tasks)

    for it in range(first, iterations + 1):
        for g in optimizer.param_groups:
            g["lr"] = (1.0 - (it - 1.0) / iterations) * LEARNING_RATE
        ended = torch.zeros(5, device=device)  # episodes, successes, spills, timeouts, valid fraction of successes
        nonfinite = 0
        task_ended = torch.zeros(len(args.tasks), 2, device=device)  # episodes, successes
        for t in range(steps):
            global_step += n
            obs_buf[t], done_buf[t] = next_obs, next_done
            with torch.no_grad():
                dist = agent.distribution(next_obs)
                action = dist.sample()
                logp_buf[t], val_buf[t] = dist.log_prob(action).sum(1), agent.critic(next_obs).flatten()
            act_buf[t] = action
            s = env_step(action)
            done = s.terminated | s.truncated
            rew_buf[t] = scale_reward(s.reward, done)
            next_obs, next_done = normalize(s.obs), done.float()
            ended += torch.stack([*(x.float().sum() for x in (done, s.success & done, s.spill & done, s.truncated & done)),
                                  s.valid_fraction[done & s.success].sum()])
            nonfinite += int(s.nonfinite.sum())
            task_ended += torch.stack([done.view(-1, per_task).sum(1), (s.success & done).view(-1, per_task).sum(1)], 1)

        with torch.no_grad():
            adv = advantages(rew_buf, val_buf, done_buf, agent.critic(next_obs).flatten(), next_done)
        flat = (obs_buf.reshape(batch, OBS_SIZE), act_buf.reshape(batch, ACT_SIZE), logp_buf.reshape(batch),
                adv.reshape(batch), (adv + val_buf).reshape(batch), val_buf.reshape(batch))
        entropy, approx_kl, v_loss, pg_loss = update(agent, optimizer, *flat)

        sps = int((global_step - start_step) / (time.time() - start))
        episodes, successes, spills, timeouts, valid = ended.tolist()
        rate = [x / max(episodes, 1) for x in (successes, spills, timeouts)]
        by_task = [s / max(e, 1) for e, s in task_ended.tolist()]
        log.writerow([it, global_step, sps, int(episodes), *rate, valid / max(successes, 1), entropy,
                      approx_kl, v_loss, pg_loss, nonfinite, *by_task])
        progress.flush()
        if it % 10 == 0 or it == iterations:
            print(f"it {it}/{iterations} step {global_step:,} sps {sps:,} | episodes {int(episodes)} success {rate[0]:.3f} "
                  f"spill {rate[1]:.3f} timeout {rate[2]:.3f} | kl {approx_kl:.4f} | nonfinite {nonfinite} | "
                  + " ".join(f"{t} {v:.3f}" for t, v in zip(args.tasks, by_task, strict=True)), flush=True)
        if it % args.save_every == 0:
            state = {"agent": agent.state_dict(), "optimizer": optimizer.state_dict(), "iteration": it,
                     "global_step": global_step, "obs_rms": (obs_rms.mean, obs_rms.var, obs_rms.count),
                     "ret_rms": (ret_rms.mean, ret_rms.var, ret_rms.count), "rng": torch.get_rng_state(),
                     "env_rng": [e.gen.get_state() for e in envs],
                     "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}
            torch.save(state, run / "ckpt.tmp")
            (run / "ckpt.tmp").replace(ckpt)  # atomic: a preemption mid-write keeps the previous checkpoint
    torch.save(agent.state_dict(), run / f"{args.exp}.cleanrl_model")
    np.savez(run / "obs_rms.npz", mean=obs_rms.mean.cpu().numpy()[None], var=obs_rms.var.cpu().numpy()[None],
             count=np.array([obs_rms.count]))
    print(f"saved {run} ({(time.time() - start) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
