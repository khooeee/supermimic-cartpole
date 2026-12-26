import torch

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.perfect_model import PerfectModel


def test_simulator_gives_no_gradients():
    sim = CartpoleSim(4)
    action = torch.zeros(4, 1, requires_grad=True)
    result = sim.step(action)
    assert not result["final_state"].requires_grad


def test_perfect_model_matches_the_simulator():
    torch.manual_seed(0)
    sim = CartpoleSim(64)
    state, context, action = sim.state, sim.context, 2 * torch.rand(64, 1) - 1
    result = sim.step(action)
    assert torch.allclose(PerfectModel()(state, action, context), result["final_state"])


def test_an_unattended_pole_falls_and_the_episode_restarts():
    torch.manual_seed(0)
    sim = CartpoleSim(64)
    fell = torch.zeros(64, dtype=torch.bool)
    for _ in range(200):
        result = sim.step(torch.zeros(64, 1))
        fell |= result["terminated"]
        assert (sim.time[result["terminated"]] == 0).all()
    assert fell.float().mean() > 0.9
