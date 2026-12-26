"""One gradient step with the paper's clipping."""

import torch


def optimize_step(optimizer, loss: torch.Tensor, clip_value: float | None = None) -> float:
    params = [p for group in optimizer.param_groups for p in group["params"]]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
    if clip_value is not None:
        torch.nn.utils.clip_grad_value_(params, clip_value)
    optimizer.step()
    return float(norm)
