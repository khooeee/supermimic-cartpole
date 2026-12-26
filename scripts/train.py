"""Train one controller and print its progress: uv run scripts/train.py"""

import argparse
from pathlib import Path

import torch

from supermimic_cartpole.config import Config
from supermimic_cartpole.run_experiment import run_experiment


def show(score: dict[str, float]) -> None:
    print(
        f"{score['seconds']:5.1f}s  {score['sim_steps']:>7,} sim steps  "
        f"score {score['return']:.3f}  falls {score['failure_rate']:6.1%}  "
        f"off target by {100 * score['distance']:.1f} cm",
        flush=True,
    )


parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=["supermimic", "ppo"], default="supermimic")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

trainer, record = run_experiment(args.method, Config(seed=args.seed), show)
print("World model error:", record.get("prediction_error", "none, PPO has no world model"))
path = Path("runs") / f"{args.method}-{args.seed}.pt"
path.parent.mkdir(exist_ok=True)
world_model = getattr(trainer, "world_model", None)
torch.save(
    {
        "policy": trainer.policy.state_dict(),
        "world_model": world_model and world_model.state_dict(),
    },
    path,
)
print("Saved", path)
