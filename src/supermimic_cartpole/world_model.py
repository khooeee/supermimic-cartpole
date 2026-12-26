"""The learned, differentiable copy of the simulator (f in the paper)."""

import torch
from torch import nn

from supermimic_cartpole.cartpole_physics import DT, SUBSTEPS
from supermimic_cartpole.networks import Normalizer, build_mlp


class WorldModel(nn.Module):
    """Predicts how the two speeds change, then moves the positions to match.

    The official code integrates the same way. The network never sees the cart's absolute
    position, because the physics is the same everywhere on the track.
    """

    # Share of a control step's speed change that has built up, on average, over its substeps.
    SUBSTEP_COEFF = (SUBSTEPS + 1) / (2 * SUBSTEPS)

    def __init__(self, hidden: tuple[int, ...]):
        super().__init__()
        self.normalizer = Normalizer(3 + 1 + 3)
        self.mlp = build_mlp(3 + 1 + 3, hidden, 2)

    @staticmethod
    def inputs(state, action, context) -> torch.Tensor:
        return torch.cat([state[..., 1:], action, context], dim=-1)

    def forward(self, state, action, context) -> torch.Tensor:
        x, v, angle, spin = state.unbind(-1)
        change = self.mlp(self.normalizer(self.inputs(state, action, context)))
        dv, dspin = change.unbind(-1)
        c, dt = self.SUBSTEP_COEFF, DT
        next_x = x + dt * (v + c * dv)
        next_angle = angle + dt * (spin + c * dspin)
        return torch.stack([next_x, v + dv, next_angle, spin + dspin], dim=-1)
