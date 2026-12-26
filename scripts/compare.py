"""Run the comparisons, several at a time: uv run scripts/compare.py methods|horizons

Writes results/<name>.json. `horizons` reuses the 32-step critic runs from `methods`.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from supermimic_cartpole.config import Config
from supermimic_cartpole.run_experiment import run_experiment

SEEDS = (0, 1, 2)
METHODS = {
    "SuperMimic": ("supermimic", {}),
    "Exact physics": ("supermimic", {"perfect_model": True}),
    "PPO": ("ppo", {}),
}
HORIZONS = {
    f"{'critic' if critic else 'no critic'}, {horizon}": (
        "supermimic",
        {"horizon": horizon, "use_critic": critic},
    )
    for critic in (True, False)
    for horizon in (8, 16, 32, 64)
    if not (critic and horizon == 32)
}


def job(label: str, method: str, options: dict, seed: int) -> dict:
    _, record = run_experiment(method, Config(seed=seed, **options))
    return {"label": label, **options, **record}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["methods", "horizons"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    table = METHODS if args.name == "methods" else HORIZONS
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [
            pool.submit(job, label, method, options, seed)
            for seed in SEEDS
            for label, (method, options) in table.items()
        ]
        for future in futures:
            record = future.result()
            records.append(record)
            last = record["scores"][-1]
            print(
                f"{record['label']:14s} seed {record['seed']}  score {last['return']:.3f}  "
                f"falls {last['failure_rate']:.1%}  {last['seconds']:.0f}s",
                flush=True,
            )
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(records, indent=1) + "\n")
