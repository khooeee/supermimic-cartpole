"""The "real" simulator: many cartpoles stepped at once, with no gradients.

The learner may only watch what goes in and out, just as SuperMimic treats MuJoCo.
"""

import math

import torch

from supermimic_cartpole.cartpole_physics import cartpole_physics
from supermimic_cartpole.tracking_task import TrackingTask


class CartpoleSim:
    EPISODE_STEPS = 500  # 10 seconds
    # Sim context: pole half-length (m), pole mass (kg), cart friction (N s/m).
    CONTEXT_LOW = torch.tensor([0.3, 0.05, 0.0])
    CONTEXT_HIGH = torch.tensor([0.7, 0.2, 0.5])

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.state = torch.zeros(num_envs, 4)  # cart pos, cart vel, pole angle, pole ang. vel
        self.context = torch.zeros(num_envs, 3)
        self.reference = torch.zeros(num_envs, 3)
        self.time = torch.zeros(num_envs, dtype=torch.long)
        self._reset(torch.ones(num_envs, dtype=torch.bool))

    @torch.no_grad()
    def step(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        """Push every cart for one control step. Finished episodes restart straight away."""
        self.state = cartpole_physics(self.state, action, self.context)
        self.time = self.time + 1
        reward = TrackingTask.reward(self.state, self.reference, self.time)
        terminated = TrackingTask.error(self.state, self.reference, self.time) > 1
        truncated = (self.time >= self.EPISODE_STEPS) & ~terminated
        outcome = {
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "final_state": self.state.clone(),
            "final_time": self.time.clone(),
            "final_reference": self.reference.clone(),
        }
        self._reset(terminated | truncated)
        return outcome

    def _reset(self, mask: torch.Tensor) -> None:
        n = self.num_envs
        context = self.CONTEXT_LOW + torch.rand(n, 3) * (self.CONTEXT_HIGH - self.CONTEXT_LOW)
        # Reference: sway amplitude (m), frequency (Hz), phase (rad).
        reference = torch.rand(n, 3) * torch.tensor([1.0, 0.2, 2 * math.pi])
        reference = reference + torch.tensor([0.0, 0.05, 0.0])
        time = torch.zeros(n, dtype=torch.long)
        spread = (2 * torch.rand(n, 4) - 1) * torch.tensor([0.3, 0.5, 0.3, 0.5])
        # Start near the target and moving with it, then knock everything off a little.
        start = TrackingTask.reference_position(reference, time)
        speed = TrackingTask.reference_velocity(reference, time)
        state = spread + torch.stack([start, speed, torch.zeros(n), torch.zeros(n)], dim=-1)
        keep = mask.unsqueeze(-1)
        self.context = torch.where(keep, context, self.context)
        self.reference = torch.where(keep, reference, self.reference)
        self.state = torch.where(keep, state, self.state)
        self.time = torch.where(mask, time, self.time)
