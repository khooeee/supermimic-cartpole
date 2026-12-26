"""The SuperMimic loop: collect, fit the world model, improve the policy (Alg. A.1)."""

import math

import torch

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.config import Config
from supermimic_cartpole.critic import Critic
from supermimic_cartpole.perfect_model import PerfectModel
from supermimic_cartpole.policy import Policy
from supermimic_cartpole.policy_learner import PolicyLearner
from supermimic_cartpole.replay_buffer import ReplayBuffer
from supermimic_cartpole.tracking_task import TrackingTask
from supermimic_cartpole.world_model import WorldModel
from supermimic_cartpole.world_model_learner import WorldModelLearner


class SuperMimicTrainer:
    def __init__(self, cfg: Config):
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        self.sim = CartpoleSim(cfg.num_envs)
        self.buffer = ReplayBuffer(cfg.buffer_steps, cfg.num_envs)
        self.world_model = WorldModel(cfg.hidden)
        self.policy, self.critic = Policy(cfg.hidden), Critic(cfg.critic_hidden)
        self.world_model_learner = WorldModelLearner(self.world_model, cfg)
        imagination = PerfectModel() if cfg.perfect_model else self.world_model
        self.policy_learner = PolicyLearner(self.policy, self.critic, imagination, cfg)
        self.sim_steps = self.iteration = 0

    def iterate(self) -> dict[str, float]:
        self._set_learning_rate()
        self.iteration += 1
        while True:
            self._collect()
            if self.buffer.filled > self.cfg.window:
                break
        world_model_loss = self.world_model_learner.update(self.buffer)
        start = self.buffer.sample(1, self.cfg.policy_batch_size)
        stats = self.policy_learner.update({name: value[0] for name, value in start.items()})
        return {"world_model_loss": world_model_loss, **stats}

    def _set_learning_rate(self) -> None:
        progress = min(self.iteration / self.cfg.iterations, 1.0)
        floor = self.cfg.final_lr_share
        share = floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2
        learner = self.policy_learner
        for optimizer in (
            self.world_model_learner.optimizer,
            learner.policy_optimizer,
            learner.critic_optimizer,
        ):
            optimizer.param_groups[0]["lr"] = share * self.cfg.lr

    @torch.no_grad()
    def _collect(self) -> None:
        sim = self.sim
        for _ in range(self.cfg.collect_steps):
            state, context, reference, time = sim.state, sim.context, sim.reference, sim.time
            obs = TrackingTask.actor_obs(state, reference, time)
            action = self.policy(obs)
            action = (action + self.cfg.action_noise * torch.randn_like(action)).clamp(-1, 1)
            result = sim.step(action)
            self.buffer.insert(
                {
                    "state": state,
                    "action": action,
                    "context": context,
                    "reference": reference,
                    "time": time,
                    "done": result["terminated"] | result["truncated"],
                }
            )
            self.world_model.normalizer.update(self.world_model.inputs(state, action, context))
            self.policy.normalizer.update(obs)
            self.critic.normalizer.update(TrackingTask.critic_obs(state, reference, time, context))
            self.sim_steps += self.cfg.num_envs
