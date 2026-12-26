"""The controller: turns what it sees into a push between -1 and 1."""

import torch
from torch import nn

from supermimic_cartpole.networks import Normalizer, build_mlp
from supermimic_cartpole.tracking_task import TrackingTask


class Policy(nn.Module):
    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(TrackingTask.OBS_DIM)
        self.mlp = build_mlp(TrackingTask.OBS_DIM, hidden, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(self.normalizer(obs)))
