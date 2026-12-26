"""Step 3 of the loop: improve the policy inside the world model (Eq. 2 and 3)."""

import torch
from torch import nn

from supermimic_cartpole.config import Config
from supermimic_cartpole.critic import Critic
from supermimic_cartpole.optimize_step import optimize_step
from supermimic_cartpole.policy import Policy
from supermimic_cartpole.tracking_task import TrackingTask


class PolicyLearner:
    def __init__(self, policy: Policy, critic: Critic, world_model: nn.Module, cfg: Config):
        self.policy, self.critic, self.world_model, self.cfg = policy, critic, world_model, cfg
        self.policy_optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
        self.max_value = 1 / (1 - cfg.gamma)  # the most reward that can ever be left

    def update(self, start: dict[str, torch.Tensor]) -> dict[str, float]:
        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        objective, rollout = self.imagine(start)
        grad_norm = optimize_step(self.policy_optimizer, -objective.mean(), clip_value=0.1)
        stats = {"imagined_return": objective.mean().item(), "grad_norm": grad_norm}
        if self.cfg.use_critic:
            stats["critic_loss"] = self._fit_critic(*rollout)
        return stats

    def imagine(self, start: dict[str, torch.Tensor]):
        """Play the policy inside the world model, keeping every step differentiable."""
        cfg = self.cfg
        state, time = start["state"], start["time"]
        reference, context = start["reference"], start["context"]
        objective, survival = 0.0, 1.0
        observations, rewards, dones = [], [], []
        for t in range(cfg.horizon):
            observations.append(TrackingTask.critic_obs(state, reference, time, context).detach())
            action = self.policy(TrackingTask.actor_obs(state, reference, time))
            state, time = self.world_model(state, action, context), time + 1
            reward = TrackingTask.reward(state, reference, time)
            done = TrackingTask.soft_termination(state, reference, time)
            objective = objective + cfg.gamma**t * survival * reward
            survival = survival * (1 - done)
            rewards.append(reward.detach())
            dones.append(done.detach())
        last = TrackingTask.critic_obs(state, reference, time, context)
        if cfg.use_critic:
            value = self.critic(last).clamp(max=self.max_value)
            objective = objective + cfg.gamma**cfg.horizon * survival * value
        observations.append(last.detach())
        return objective, (torch.stack(observations), torch.stack(rewards), torch.stack(dones))

    def _fit_critic(self, observations, rewards, dones) -> float:
        cfg = self.cfg
        self.critic.requires_grad_(True)
        with torch.no_grad():
            values = self.critic(observations)
            target, targets = values[-1], []
            for t in reversed(range(cfg.horizon)):
                blend = (1 - cfg.lam) * values[t + 1] + cfg.lam * target
                target = rewards[t] + cfg.gamma * (1 - dones[t]) * blend
                targets.append(target)
            targets = torch.stack(targets[::-1]).clamp(max=self.max_value).flatten()
        inputs, total = observations[:-1].flatten(0, 1), 0.0
        for _ in range(cfg.critic_epochs):
            for index in torch.randperm(len(targets)).chunk(cfg.critic_minibatches):
                loss = (self.critic(inputs[index]) - targets[index]).pow(2).mean()
                optimize_step(self.critic_optimizer, loss)
                total += loss.item()
        return total / (cfg.critic_epochs * cfg.critic_minibatches)
