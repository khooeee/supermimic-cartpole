from supermimic_cartpole.config import Config
from supermimic_cartpole.perfect_model import PerfectModel
from supermimic_cartpole.supermimic_trainer import SuperMimicTrainer
from supermimic_cartpole.world_model_learner import WorldModelLearner


def test_loss_falls_with_training():
    trainer = SuperMimicTrainer(Config(num_envs=64, wm_batch_size=128))
    for _ in range(4):
        trainer._collect()
    learner = trainer.world_model_learner
    first = learner.update(trainer.buffer)
    for _ in range(60):
        last = learner.update(trainer.buffer)
    assert last < first / 5


def test_exact_physics_scores_a_perfect_loss():
    """Catches windows whose states, pushes or contexts are out of step with each other."""
    trainer = SuperMimicTrainer(Config(num_envs=64))
    for _ in range(4):
        trainer._collect()
    learner = trainer.world_model_learner
    batch = trainer.buffer.sample(9, 128)
    learner.world_model = PerfectModel()
    assert WorldModelLearner.loss(learner, batch) < 1e-6
