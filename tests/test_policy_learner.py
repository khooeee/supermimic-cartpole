import torch

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.config import Config
from supermimic_cartpole.critic import Critic
from supermimic_cartpole.perfect_model import PerfectModel
from supermimic_cartpole.policy import Policy
from supermimic_cartpole.policy_learner import PolicyLearner


def make(**options):
    torch.manual_seed(0)
    cfg = Config(**options)
    learner = PolicyLearner(Policy((32,)), Critic((32,)), PerfectModel(), cfg)
    sim = CartpoleSim(64)
    start = {k: getattr(sim, k) for k in ("state", "context", "reference", "time")}
    return learner, start


def test_gradient_flows_back_through_every_imagined_step():
    learner, start = make(horizon=32, use_critic=False)
    start["state"].requires_grad_(True)
    objective, _ = learner.imagine(start)
    objective.sum().backward()
    assert start["state"].grad.abs().sum(0).min() > 0
    assert all(p.grad.abs().sum() > 0 for p in learner.policy.parameters())


def test_without_a_critic_the_objective_is_only_the_imagined_reward():
    learner, start = make(horizon=4, use_critic=False)
    objective, (_, rewards, dones) = learner.imagine(start)
    survival, expected = torch.ones(64), torch.zeros(64)
    for t in range(4):
        expected += 0.99**t * survival * rewards[t]
        survival *= 1 - dones[t]
    assert torch.allclose(objective, expected)


def test_updating_the_policy_leaves_the_critic_loss_falling():
    learner, start = make(horizon=8)
    losses = [learner.update(start)["critic_loss"] for _ in range(30)]
    assert losses[-1] < losses[0]
