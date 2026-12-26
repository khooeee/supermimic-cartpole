import torch

from supermimic_cartpole.replay_buffer import ReplayBuffer


def test_windows_are_consecutive_and_stay_inside_one_episode():
    torch.manual_seed(0)
    buffer = ReplayBuffer(buffer_steps=50, num_envs=3)
    episode = torch.zeros(3, dtype=torch.long)
    for step in range(120):  # more than fits, so the oldest steps are overwritten
        done = torch.rand(3) < 0.1
        buffer.insert({"step": torch.full((3,), step), "episode": episode, "done": done})
        episode = episode + done
    batch = buffer.sample(length=9, batch_size=500)
    assert batch["step"].shape == (9, 500)
    assert (batch["step"].diff(dim=0) == 1).all()
    assert (batch["episode"] == batch["episode"][0]).all()
    assert batch["step"].min() >= 70
