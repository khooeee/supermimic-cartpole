"""The task: keep the pole up while the cart follows a moving target.

The target plays the part of the paper's reference motion. Everything here is a plain
formula, so the simulator and the imagined rollouts share it (an "analytic head").
"""

import math

import torch

from supermimic_cartpole.cartpole_physics import DT


class TrackingTask:
    LOOKAHEAD_STEPS = torch.tensor([0, 5, 10, 15, 20])  # future target frames in the goal
    MAX_DISTANCE = 1.0  # metres from the target before the episode fails
    MAX_ANGLE = 0.6  # radians of pole tilt before the episode fails
    SOFTNESS = 0.05
    SENSOR_NOISE = torch.tensor([0.05, 0.01, 0.05])

    OBS_DIM = 3 + 5
    CRITIC_DIM = 3 + 5 + 3

    @classmethod
    def reference_position(cls, reference: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        amplitude, frequency, phase = reference.unbind(-1)
        return amplitude * torch.sin(2 * math.pi * frequency * time * DT + phase)

    @classmethod
    def reference_velocity(cls, reference: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        amplitude, frequency, phase = reference.unbind(-1)
        rate = 2 * math.pi * frequency
        return amplitude * rate * torch.cos(rate * time * DT + phase)

    @classmethod
    def goal(cls, state, reference, time) -> torch.Tensor:
        """Where the target is and will be, relative to the cart."""
        times = time.unsqueeze(-1) + cls.LOOKAHEAD_STEPS
        return cls.reference_position(reference.unsqueeze(-2), times) - state[..., :1]

    @classmethod
    def actor_obs(cls, state, reference, time) -> torch.Tensor:
        """What the policy sees: noisy sensors and the goal, never the sim context."""
        sensors = state[..., 1:] + cls.SENSOR_NOISE * torch.randn_like(state[..., 1:])
        return torch.cat([sensors, cls.goal(state, reference, time)], dim=-1)

    @classmethod
    def critic_obs(cls, state, reference, time, context) -> torch.Tensor:
        return torch.cat([state[..., 1:], cls.goal(state, reference, time), context], dim=-1)

    @classmethod
    def reward(cls, state, reference, time) -> torch.Tensor:
        """Between 0 and 1 per step."""
        distance = state[..., 0] - cls.reference_position(reference, time)
        on_target = torch.exp(-((distance / 0.2) ** 2))
        upright = torch.exp(-((state[..., 2] / 0.4) ** 2))
        return 0.7 * on_target + 0.3 * upright

    @classmethod
    def error(cls, state, reference, time) -> torch.Tensor:
        """Above 1 means the episode has failed."""
        distance = (state[..., 0] - cls.reference_position(reference, time)).abs()
        return torch.maximum(distance / cls.MAX_DISTANCE, state[..., 2].abs() / cls.MAX_ANGLE)

    @classmethod
    def soft_termination(cls, state, reference, time) -> torch.Tensor:
        """A smooth stand-in for "failed", so gradients can flow through survival."""
        return torch.sigmoid((cls.error(state, reference, time) - 1) / cls.SOFTNESS)
