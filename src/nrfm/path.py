"""The linear noising path z_t = (1 - t) x + t e and helpers shared across modules."""

import torch
from torch import Tensor


def bcast(t: Tensor, x: Tensor) -> Tensor:
    """Reshape a per-sample `[B]` tensor to broadcast against `x` of shape `[B, ...]`."""
    return t.view(-1, *[1] * (x.ndim - 1))


def noise_level(t: Tensor) -> Tensor:
    """sigma = beta_t / alpha_t: x + sigma * e, rescaled by 1 / (1 + sigma), is the path at time t."""
    return t / (1 - t)


def time_threshold(sigma: Tensor, t_margin: float) -> Tensor:
    """The path time an observation at noise level sigma supervises strictly above: -inf for a clean
    one (sigma = 0, every time), sigma / (1 + sigma) + t_margin for a noisy one (its own level plus the margin)."""
    return torch.where(sigma == 0, -torch.inf, sigma / (1 + sigma) + t_margin)


def admissible(sigma: Tensor, t: Tensor, t_margin: float) -> Tensor:
    """Whether an observation at noise level sigma supervises path time t: t > `time_threshold`. The one
    predicate the ambient objectives (their `valid`) and the time-first sampler (src/data.py) share."""
    return (sigma == 0) | (t > sigma / (1 + sigma) + t_margin)


def interpolate(x: Tensor, e: Tensor, t: Tensor) -> Tensor:
    t = bcast(t, x)
    return (1 - t) * x + t * e


def expand_mask(mask: Tensor, x: Tensor) -> Tensor:
    """A `Batch.mask`, which covers a leading part of `x`'s shape, viewed to broadcast against `x`."""
    return mask.view(*mask.shape, *[1] * (x.ndim - mask.ndim))


def sq_err(pred: Tensor, target: Tensor, mask: Tensor | None) -> Tensor:
    """Per-sample squared error summed over the non-batch dimensions of the real entries."""
    err = (pred - target) ** 2
    if mask is not None:
        err = err * expand_mask(mask, err)
    return err.flatten(1).sum(1)


def mean_sq_err(pred: Tensor, target: Tensor, mask: Tensor | None) -> Tensor:
    """Squared error averaged over the real entries, for logging."""
    err = (pred - target) ** 2
    if mask is None:
        return err.mean()
    mask = expand_mask(mask, err).expand_as(err)
    return (err * mask).sum() / mask.sum()
