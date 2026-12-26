"""Stands in for the world model with the exact physics, to show the best it could do."""

from torch import nn

from supermimic_cartpole.cartpole_physics import cartpole_physics


class PerfectModel(nn.Module):
    def forward(self, state, action, context):
        return cartpole_physics(state, action, context)
