"""Estimates how much reward is still to come from a state."""

import torch
from torch import nn

from supermimic_cartpole.networks import Normalizer, build_mlp
from supermimic_cartpole.tracking_task import TrackingTask


class Critic(nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(TrackingTask.CRITIC_DIM)
        self.mlp = build_mlp(TrackingTask.CRITIC_DIM, hidden, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.normalizer(obs)).squeeze(-1)
