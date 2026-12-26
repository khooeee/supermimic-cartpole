# SuperMimic toy

A laptop-sized copy of the training method in the SuperMimic paper (arXiv 2610.28480), on a cartpole. Results and findings are in [README.md](README.md).

Check changes with `uv run ruff check . && uv run pytest -q`.

## Code map (`src/supermimic_toy/`)

- **Task and simulator:** `tracking_task.py` (goal, reward, failure), `cartpole_sim.py` (the black-box simulator), `cartpole_physics.py` (exact equations).
- **The method:** `supermimic_trainer.py` (the loop), `world_model.py` and `world_model_learner.py` (Eq. 1), `policy.py`, `critic.py` and `policy_learner.py` (Eq. 2 and 3), `replay_buffer.py`.
- **Comparisons:** `ppo_trainer.py`, `perfect_model.py` (imagine with exact physics).
- **Scoring:** `evaluate.py`, `prediction_error.py`, `run_experiment.py`. Every knob is in `config.py`.
- **`scripts/`:** `train.py`, `compare.py`, `plot.py`, `animate.py`. Charts and numbers go to `results/`; saved controllers go to `runs/`, which git ignores.

## Rules

- The learner never uses `cartpole_physics.py`. Only the simulator and `perfect_model.py` may.
- Score controllers in the simulator, never in the world model.
- When code that affects training changes, rerun `compare.py` and `plot.py` and update the README numbers together.
- Report every seed. Don't change settings for one method only without saying so in the README.
