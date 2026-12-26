"""Every knob of a run. Comments give the paper's value where the toy differs."""

from dataclasses import dataclass


@dataclass
class Config:
    seed: int = 0
    # Data collection
    num_envs: int = 256  # paper: 4096
    collect_steps: int = 8  # simulator steps per environment between updates
    buffer_steps: int = 500  # paper: 1000 per environment
    action_noise: float = 0.1
    # World model
    window: int = 8  # k in Eq. 1
    wm_batches: int = 4  # paper: 10
    wm_batch_size: int = 256  # paper: 2048
    # Imagination and policy
    horizon: int = 32  # H in Eq. 2
    policy_batch_size: int = 256  # paper: 4096
    gamma: float = 0.99
    lam: float = 0.95
    use_critic: bool = True
    critic_epochs: int = 5
    critic_minibatches: int = 4
    # Shared
    lr: float = 3e-4  # paper: 2e-4
    iterations: int = 300  # the learning rate falls along a cosine over these
    final_lr_share: float = 0.03
    hidden: tuple[int, ...] = (128, 128)  # paper: (2048, 2048, 2048) world model
    critic_hidden: tuple[int, ...] = (64, 64)  # paper: (256, 128)
    # Ceiling check: imagine with the exact physics instead of the learned model.
    perfect_model: bool = False
