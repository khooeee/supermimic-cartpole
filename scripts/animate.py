"""Show one trained controller in its world model and in the simulator, side by side.

Run scripts/train.py first, then: uv run scripts/animate.py
"""

import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from supermimic_cartpole.cartpole_sim import CartpoleSim
from supermimic_cartpole.config import Config
from supermimic_cartpole.perfect_model import PerfectModel
from supermimic_cartpole.policy import Policy
from supermimic_cartpole.tracking_task import TrackingTask
from supermimic_cartpole.world_model import WorldModel

WIDTH, PANEL, SCALE = 720, 210, 2  # drawn at twice the size, then shrunk to smooth edges
METRE = 210  # pixels
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


@torch.no_grad()
def play(policy, model, start: dict[str, torch.Tensor], steps: int) -> torch.Tensor:
    state, time, states = start["state"], start["time"], []
    for _ in range(steps):
        states.append(state)
        action = policy(TrackingTask.actor_obs(state, start["reference"], time))
        state, time = model(state, action, start["context"]), time + 1
    return torch.stack(states)


def stayed_up(states: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    time = torch.arange(len(states)).unsqueeze(1)
    return (TrackingTask.error(states, reference, time) <= 1).all(0)


def average_score(states: torch.Tensor, reference: torch.Tensor) -> float:
    """Reward per step, counting episodes that fail as zero."""
    reward = TrackingTask.reward(states, reference, torch.arange(len(states)).unsqueeze(1))
    return (reward.mean(0) * stayed_up(states, reference)).mean().item()


def draw_panel(draw, top: int, title: str, state, target: float, length: float, font) -> None:
    s = SCALE
    floor = (top + 175) * s
    draw.text((20 * s, (top + 12) * s), title, fill=INK, font=font)
    draw.line((20 * s, floor, (WIDTH - 20) * s, floor), fill="#d0d0d0", width=2 * s)
    mark = (WIDTH / 2 + target * METRE) * s
    draw.polygon(
        [(mark, floor + 4 * s), (mark - 8 * s, floor + 18 * s), (mark + 8 * s, floor + 18 * s)],
        fill=ORANGE,
    )
    x, y, angle = (WIDTH / 2 + state[0].item() * METRE) * s, floor - 22 * s, state[2].item()
    draw.rounded_rectangle(
        (x - 26 * s, floor - 24 * s, x + 26 * s, floor - 4 * s), radius=4 * s, fill=INK
    )
    reach = 2 * length * 100 * s
    tip = (x + reach * math.sin(angle), y - reach * math.cos(angle))
    draw.line((x, y, *tip), fill=BLUE, width=7 * s)
    for cx, cy in ((x, y), tip):
        draw.ellipse((cx - 3.5 * s, cy - 3.5 * s, cx + 3.5 * s, cy + 3.5 * s), fill=BLUE)


def main() -> None:
    cfg = Config()
    policy, world_model = Policy(cfg.hidden), WorldModel(cfg.hidden)
    saved = torch.load("runs/supermimic-0.pt")
    policy.load_state_dict(saved["policy"])
    world_model.load_state_dict(saved["world_model"])

    torch.manual_seed(3)
    sim = CartpoleSim(512)
    start = {k: getattr(sim, k) for k in ("state", "context", "reference", "time")}
    imagined = play(policy, world_model, start, CartpoleSim.EPISODE_STEPS)
    real = play(policy, PerfectModel(), start, CartpoleSim.EPISODE_STEPS)
    print(f"Score over 10 s: {average_score(imagined, start['reference']):.3f} imagined, "
          f"{average_score(real, start['reference']):.3f} real")  # fmt: skip

    # Show the fastest target among the episodes that stay up in both.
    speed = start["reference"][:, 0] * start["reference"][:, 1]
    both = stayed_up(imagined, start["reference"]) & stayed_up(real, start["reference"])
    episode = int((speed * both).argmax())
    print(f"Stayed up in both: {both.float().mean():.1%}")
    font = ImageFont.load_default(size=15 * SCALE)
    frames = []
    for t in range(0, 400, 2):
        image = Image.new("RGB", (WIDTH * SCALE, 2 * PANEL * SCALE), "white")
        draw = ImageDraw.Draw(image)
        target = TrackingTask.reference_position(
            start["reference"][episode], torch.tensor(t)
        ).item()
        length = start["context"][episode, 0].item()
        for top, title, states in (
            (0, "Imagined: inside the learned world model", imagined),
            (PANEL, "Real: in the simulator", real),
        ):
            draw_panel(draw, top, title, states[t, episode], target, length, font)
        frames.append(image.resize((WIDTH, 2 * PANEL), Image.LANCZOS))
    palette = frames[0].quantize(64)  # one palette for all, so colours do not flicker
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    out = Path("results/rollout.gif")
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0)
    print("Saved", out)


if __name__ == "__main__":
    main()
