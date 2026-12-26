"""Train one controller and record its score in the real simulator along the way."""

import time

import torch

from supermimic_cartpole.config import Config
from supermimic_cartpole.evaluate import evaluate
from supermimic_cartpole.ppo_trainer import PpoTrainer
from supermimic_cartpole.prediction_error import prediction_error
from supermimic_cartpole.supermimic_trainer import SuperMimicTrainer

EVALUATIONS = 20


def run_experiment(method: str, cfg: Config, on_score=lambda score: None):
    """Both methods get the same number of simulator steps. Returns (trainer, record)."""
    torch.set_num_threads(1)
    budget = cfg.iterations * cfg.collect_steps * cfg.num_envs
    trainer = {"supermimic": SuperMimicTrainer, "ppo": PpoTrainer}[method](cfg)
    scores, seconds = [], 0.0
    while True:
        if trainer.sim_steps >= len(scores) * budget / EVALUATIONS:
            score = {"sim_steps": trainer.sim_steps, "seconds": seconds}
            scores.append(score | evaluate(trainer.policy))
            on_score(scores[-1])
        if trainer.sim_steps >= budget:
            break
        began = time.perf_counter()
        trainer.iterate()
        seconds += time.perf_counter() - began
    record = {"method": method, "seed": cfg.seed, "scores": scores}
    if method == "supermimic":
        record["prediction_error"] = {
            steps: prediction_error(trainer.world_model, trainer.policy, steps)
            for steps in (8, 32, 100)
        }
    return trainer, record
