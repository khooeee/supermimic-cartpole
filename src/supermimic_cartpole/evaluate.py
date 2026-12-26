"""Score a policy in the real simulator on a fixed set of unseen episodes."""

import torch

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.tracking_task import TrackingTask

EVAL_SEED = 12345


@torch.no_grad()
def evaluate(policy, episodes: int = 512) -> dict[str, float]:
    """`return` is the share of the best possible reward; failing early scores low."""
    with torch.random.fork_rng():
        torch.manual_seed(EVAL_SEED)
        sim = CartpoleSim(episodes)
        alive = torch.ones(episodes, dtype=torch.bool)
        total, distance = torch.zeros(episodes), torch.zeros(episodes)
        steps_alive = torch.zeros(episodes)
        for _ in range(CartpoleSim.EPISODE_STEPS):
            action = policy(TrackingTask.actor_obs(sim.state, sim.reference, sim.time))
            result = sim.step(action)
            target = TrackingTask.reference_position(
                result["final_reference"], result["final_time"]
            )
            total += alive * result["reward"]
            distance += alive * (result["final_state"][:, 0] - target).abs()
            steps_alive += alive
            alive &= ~result["terminated"]
        return {
            "return": (total / CartpoleSim.EPISODE_STEPS).mean().item(),
            "failure_rate": 1 - alive.float().mean().item(),
            "distance": (distance.sum() / steps_alive.sum()).item(),
        }
