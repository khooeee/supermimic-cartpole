"""The usual way to train such a controller: PPO, trial and error in the simulator."""

import torch
from torch import nn
from torch.distributions import Normal

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.config import Config
from supermimic_cartpole.critic import Critic
from supermimic_cartpole.policy import Policy
from supermimic_cartpole.tracking_task import TrackingTask


class PpoTrainer:
    """Common defaults for robot control; same networks and simulator as SuperMimic."""

    ROLLOUT, EPOCHS, MINIBATCHES = 24, 5, 4
    CLIP, TARGET_KL, ENTROPY = 0.2, 0.01, 0.0

    def __init__(self, cfg: Config):
        torch.manual_seed(cfg.seed)
        self.cfg, self.sim, self.sim_steps = cfg, CartpoleSim(cfg.num_envs), 0
        self.policy, self.critic = Policy(cfg.hidden), Critic(cfg.critic_hidden)
        self.log_std = nn.Parameter(torch.tensor([-0.7]))  # starts near 0.5
        self.lr = 1e-3
        self.params = [*self.policy.parameters(), *self.critic.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)

    def iterate(self) -> dict[str, float]:
        batch = self._collect()
        size, kls = len(batch["advantage"]), []
        for _ in range(self.EPOCHS):
            for index in torch.randperm(size).chunk(self.MINIBATCHES):
                kls.append(self._update({k: v[index] for k, v in batch.items()}))
        self.policy.normalizer.update(batch["obs"])
        self.critic.normalizer.update(batch["critic_obs"])
        return {"kl": sum(kls) / len(kls)}

    @torch.no_grad()
    def _collect(self) -> dict[str, torch.Tensor]:
        sim, gamma, steps = self.sim, self.cfg.gamma, []
        for _ in range(self.ROLLOUT):
            now = (sim.state, sim.reference, sim.time)
            context = sim.context
            obs, critic_obs = TrackingTask.actor_obs(*now), TrackingTask.critic_obs(*now, context)
            mean = self.policy(obs)
            action = Normal(mean, self.log_std.exp()).sample()
            result = sim.step(action)
            after = (result["final_state"], result["final_reference"], result["final_time"])
            steps.append(
                {
                    "obs": obs,
                    "critic_obs": critic_obs,
                    "action": action,
                    "mean": mean,
                    "log_prob": Normal(mean, self.log_std.exp()).log_prob(action).sum(-1),
                    "value": self.critic(critic_obs),
                    "next_value": self.critic(TrackingTask.critic_obs(*after, context))
                    * ~result["terminated"],
                    "reward": result["reward"],
                    "ended": result["terminated"] | result["truncated"],
                }
            )
        self.sim_steps += self.ROLLOUT * self.cfg.num_envs
        advantage = 0.0
        for step in reversed(steps):
            delta = step["reward"] + gamma * step["next_value"] - step["value"]
            advantage = delta + gamma * self.cfg.lam * ~step["ended"] * advantage
            step["advantage"], step["return"] = advantage, advantage + step["value"]
        batch = {k: torch.cat([s[k] for s in steps]) for k in steps[0]}
        batch["std"] = self.log_std.exp().expand_as(batch["mean"]).clone()
        spread = batch["advantage"].std() + 1e-8
        batch["advantage"] = (batch["advantage"] - batch["advantage"].mean()) / spread
        return batch

    def _update(self, b: dict[str, torch.Tensor]) -> float:
        dist = Normal(self.policy(b["obs"]), self.log_std.exp())
        with torch.no_grad():
            kl = torch.distributions.kl_divergence(Normal(b["mean"], b["std"]), dist).mean().item()
            if kl > 2 * self.TARGET_KL:
                self.lr = max(1e-5, self.lr / 1.5)
            elif kl < self.TARGET_KL / 2:
                self.lr = min(1e-2, self.lr * 1.5)
            self.optimizer.param_groups[0]["lr"] = self.lr
        ratio = (dist.log_prob(b["action"]).sum(-1) - b["log_prob"]).exp()
        clipped = ratio.clamp(1 - self.CLIP, 1 + self.CLIP)
        gain = torch.minimum(ratio * b["advantage"], clipped * b["advantage"]).mean()
        value_loss = (self.critic(b["critic_obs"]) - b["return"]).pow(2).mean()
        loss = -gain + value_loss - self.ENTROPY * dist.entropy().mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Clipped apart, so large value errors do not shrink the policy's step.
        nn.utils.clip_grad_norm_([*self.policy.parameters(), self.log_std], 1.0)
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.optimizer.step()
        return kl
