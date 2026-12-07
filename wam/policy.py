"""CleanRL's ppo_continuous_action Agent (vwxyzjn/cleanrl@fe8d8a0, MIT, scripts/CLEANRL_LICENSE) with a fixed action std,
and loading a trained one for evaluation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.distributions.normal import Normal

OBS_SIZE, ACT_SIZE, HIDDEN = 43, 4, 64
# With actions clipped to [-1, 1], a learned std is inflated by the entropy bonus at no cost (W1 reached 5-10).
ACTION_STD = 0.5


def _layer(n_in: int, n_out: int, std: float = math.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class Agent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.critic = nn.Sequential(_layer(OBS_SIZE, HIDDEN), nn.Tanh(), _layer(HIDDEN, HIDDEN), nn.Tanh(),
                                    _layer(HIDDEN, 1, std=1.0))
        self.actor_mean = nn.Sequential(_layer(OBS_SIZE, HIDDEN), nn.Tanh(), _layer(HIDDEN, HIDDEN), nn.Tanh(),
                                        _layer(HIDDEN, ACT_SIZE, std=0.01))
        # A parameter only so saved models keep CleanRL's layout.
        self.actor_logstd = nn.Parameter(torch.full((1, ACT_SIZE), math.log(ACTION_STD)), requires_grad=False)

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.actor_mean(obs)
        return Normal(mean, self.actor_logstd.exp().expand_as(mean))


def run_dir(exp: str, seed: int) -> Path:
    return Path(f"runs/WamFamilyContactFK-v0__{exp}__{seed}__w")


class Frozen:
    """A trained actor's mean action, with its observation normalisation frozen at the trained statistics."""

    def __init__(self, exp: str, seed: int) -> None:
        run = run_dir(exp, seed)
        weights = torch.load(run / f"{exp}.cleanrl_model", map_location="cpu", weights_only=True)
        self.actor = Agent().actor_mean
        self.actor.load_state_dict({k.removeprefix("actor_mean."): v for k, v in weights.items()
                                    if k.startswith("actor_mean.")})
        stats = np.load(run / "obs_rms.npz")  # one row per training process, pooled
        w = stats["count"][:, None]
        self.mean = (w * stats["mean"]).sum(0) / w.sum()
        self.var = (w * (stats["var"] + (stats["mean"] - self.mean) ** 2)).sum(0) / w.sum()

    def __call__(self, obs: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        x = np.clip((obs - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)
        with torch.no_grad():
            return np.clip(self.actor(torch.tensor(x)[None])[0].numpy(), -1, 1)
