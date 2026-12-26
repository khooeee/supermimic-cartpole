"""Step 2 of the loop: teach the world model to predict the simulator (Eq. 1)."""

import torch

from supermimic_cartpole.config import Config
from supermimic_cartpole.optimize_step import optimize_step
from supermimic_cartpole.replay_buffer import ReplayBuffer
from supermimic_cartpole.world_model import WorldModel


class WorldModelLearner:
    # An error this big counts as 1 in the loss (m, m/s, rad, rad/s). The official code does the
    # same, but its humanoid numbers barely weigh the pole here and leave the model unusable.
    NOMINAL_ERROR = torch.tensor([0.01, 0.1, 0.01, 0.1])

    def __init__(self, world_model: WorldModel, cfg: Config):
        self.world_model, self.cfg = world_model, cfg
        self.optimizer = torch.optim.Adam(world_model.parameters(), lr=cfg.lr)

    def update(self, buffer: ReplayBuffer) -> float:
        total = 0.0
        self.world_model.requires_grad_(True)
        for _ in range(self.cfg.wm_batches):
            batch = buffer.sample(self.cfg.window + 1, self.cfg.wm_batch_size)
            loss = self.loss(batch)
            optimize_step(self.optimizer, loss)
            total += loss.item()
        return total / self.cfg.wm_batches

    def loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Start from a logged state, replay the logged pushes, compare every step."""
        state, loss = batch["state"][0], 0.0
        for j in range(self.cfg.window):
            state = self.world_model(state, batch["action"][j], batch["context"][0])
            loss = loss + (((state - batch["state"][j + 1]) / self.NOMINAL_ERROR) ** 2).mean()
        return loss / self.cfg.window
