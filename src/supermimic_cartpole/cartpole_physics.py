"""The exact cartpole equations. Only the simulator and the ceiling check may use them."""

import torch

DT = 0.02  # seconds per control step
SUBSTEPS = 4
MAX_FORCE = 10.0  # newtons
GRAVITY = 9.81
CART_MASS = 1.0  # kg


def cartpole_physics(state, action, context) -> torch.Tensor:
    """Advance [cart pos, cart vel, pole angle, pole ang. vel] by one control step."""
    dt = DT / SUBSTEPS
    x, v, angle, spin = state.unbind(-1)
    length, mass, friction = context.unbind(-1)
    force = MAX_FORCE * action.clamp(-1, 1).squeeze(-1)
    total = CART_MASS + mass
    for _ in range(SUBSTEPS):
        sin, cos = angle.sin(), angle.cos()
        push = (force - friction * v + mass * length * spin**2 * sin) / total
        spin_acc = (GRAVITY * sin - cos * push) / (length * (4 / 3 - mass * cos**2 / total))
        v = v + dt * (push - mass * length * spin_acc * cos / total)
        spin = spin + dt * spin_acc
        x, angle = x + dt * v, angle + dt * spin
    return torch.stack([x, v, angle, spin], dim=-1)
