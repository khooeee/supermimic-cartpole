"""How far the world model drifts from the simulator when left to run on its own."""

import torch

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.evaluate import EVAL_SEED
from supermimic_cartpole.tracking_task import TrackingTask


@torch.no_grad()
def prediction_error(world_model, policy, steps: int = 32, episodes: int = 512) -> dict[str, float]:
    """Mean cart (cm) and pole (degrees) error after `steps` steps on the same pushes."""
    with torch.random.fork_rng():
        torch.manual_seed(EVAL_SEED + 1)
        sim = CartpoleSim(episodes)
        guess, context = sim.state, sim.context
        alive = torch.ones(episodes, dtype=torch.bool)
        for _ in range(steps):
            action = policy(TrackingTask.actor_obs(sim.state, sim.reference, sim.time))
            action = (action + 0.1 * torch.randn_like(action)).clamp(-1, 1)
            guess = world_model(guess, action, context)
            result = sim.step(action)
            alive &= ~result["terminated"]
        if not alive.any():
            return {"cart_cm": float("nan"), "pole_deg": float("nan")}
        gap = (guess - result["final_state"]).abs()[alive].mean(0)
        return {"cart_cm": 100 * gap[0].item(), "pole_deg": torch.rad2deg(gap[2]).item()}
