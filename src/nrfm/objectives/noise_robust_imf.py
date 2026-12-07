"""iMF trained on partly noisy data with an ambient target: the exact training on Gaussian-noisy
data of Daras et al., "Consistent Diffusion Meets Tweedie" (ICML 2024), for t above a sample's
noise level, applied to the iMF velocity regression. Its consistency loss for lower t is not
used: noisy samples are skipped there and clean samples cover those times.

A sample observed as y = x + sigma * eta (sigma = 0 if clean) sits at path time
t_n = sigma / (1 + sigma). For t > t_n it is noised to the same marginal as clean
data, z_t = (1 - t) y + t sqrt(1 - c) e with c = sigma^2 (1 - t)^2 / t^2. Then
x_hat = (y - c z_t / (1 - t)) / (1 - c) satisfies E[x_hat | z_t] = E[x | z_t], so
v_hat = (z_t - x_hat) / t is an unbiased target for the velocity and replaces e - x in
the iMF loss, whose minimiser it leaves unchanged under plain squared error
(norm_p = 0; adaptive weighting makes the minimiser a loss-weighted mean).
Expanding z_t, the target is v_hat = sqrt(1 - c) (1 + c / ((1 - t)(1 - c))) e - y, computed in that form to avoid
cancellation at small t. Noisy samples with t <= t_n + t_margin are masked out
(the target's variance grows as 1 / (1 - c)).
For sigma = 0 everything reduces to iMF.

Samples a non-Gaussian corruption touched (`Batch.nongaussian`: blur) are refused unless
`nongaussian: as_gaussian`, which trains them as if their observation were Gaussian noise of their
recorded sigma: as clean at sigma 0 (blur treated as clean), or above their level with the Gaussian
target (Ambient Omni's front end: blur plus Gaussian noise at an annotated level). This is the
experiment, not a correction: the target is unbiased only for Gaussian observations.

`guidance=True` trains class-conditionally as iMF does (src/nrfm/objectives/imf.py), with v_hat in
place of e - x: the guided target is v_hat + (1 - 1/omega)(v_cond - v_uncond). The guidance term
is the network's own prediction at z_t, so E[target | z_t] is iMF's guided target and the
ambient target stays unbiased; noisy samples still train only above their noise level.

`weighting: inverse_variance` (off by default) weights each sample by 1 / Var(v_hat | z_t), exactly decomposed as
Var(eps - x_0 | z_t) + d c / ((1 - t)^2 (1 - c)): given x_0 and z_t the observation y is Gaussian, so v_hat has
conditional mean (z_t - x_0) / t (the clean target's) and that per-coordinate variance. The clean part depends on t
only and is estimated by the running mean (decay RUNNING) of past batches' clean v-losses in T_BINS bins of t; the
noise part is exact. Weights are fixed before the batch updates the estimate, normalised to mean 1 over the valid
samples, without gradient, and the same for both terms: they depend on (t, sigma) and past batches only, so the
minimiser stays E[v_hat | z_t] (unlike the per-sample adaptive weight, norm_p > 0). d counts each sample's real entries
(Batch.mask). The running state lives per network instance and is checkpointed (`running_state`), so a resumed run is
bitwise identical; training without clean samples raises after CLEAN_WAIT batches.
"""

import weakref

import torch

from nrfm.data import Batch
from nrfm.objectives.imf import (adp_wt_fn, compound, cond_drop, guidance_fn, sample_cfg_interval,
                                sample_cfg_scale, sample_tr, v_cond_fn)
from nrfm.path import bcast, expand_mask, sq_err

T_BINS, RUNNING, CLEAN_WAIT = 10, 0.99, 100
_clean = weakref.WeakKeyDictionary()   # network -> {"v_clean": running mean of clean v-losses per t bin, "waited": batches}


def t_bin(t: torch.Tensor) -> torch.Tensor:
    return (t * T_BINS).long().clamp(0, T_BINS - 1)


def noise_excess(t: torch.Tensor, sigma: torch.Tensor, d) -> torch.Tensor:
    """d Var(v_hat | x_0, z_t) per sample (d its number of real entries): given x_0 and z_t, y is Gaussian, and each
    coordinate of v_hat has variance c / ((1 - t)^2 (1 - c)) = sigma^2 / (t^2 (1 - c)), c = sigma^2 (1 - t)^2 / t^2."""
    c = (sigma * (1 - t) / t) ** 2
    return d * sigma ** 2 / (t ** 2 * (1 - c))


def real_entries(y: torch.Tensor, mask) -> torch.Tensor:
    """Per sample, the number of entries the loss sums over (all, or the real ones of a Batch.mask)."""
    ones = torch.ones_like(y)
    return (ones if mask is None else ones * expand_mask(mask, y)).flatten(1).sum(1)


def running_state(net):
    """The weighting's running state for checkpoints (None when the option is unused); `load_running_state` restores it."""
    state = _clean.get(net)
    return None if state is None else {"v_clean": state["v_clean"].cpu(), "waited": state["waited"]}


def load_running_state(net, state) -> None:
    device = next(net.parameters()).device
    _clean[net] = {"v_clean": state["v_clean"].to(device), "waited": state["waited"]}


@torch.no_grad()
def inverse_variance(net, t, sigma, valid, d) -> torch.Tensor:
    """Per-sample weights 1 / Var(v_hat | z_t) = 1 / (V_clean(t) + noise_excess), mean 1 over the valid samples.
    V_clean(t) is the running mean of past batches' clean v-losses in the sample's t bin (bins not yet seen take
    the mean of those seen; uniform weights before any): the weight depends on (t, sigma) and that state only, never
    on the sample's own target or residual, so the minimiser E[v_hat | z_t] is unchanged."""
    state = _clean.get(net)
    if state is None or state["v_clean"].isnan().all():
        w = valid.to(t.dtype)
    else:
        v_clean = state["v_clean"]
        v_clean = torch.where(v_clean.isnan(), v_clean.nanmean(), v_clean)[t_bin(t)]
        w = torch.where(valid, 1 / (v_clean + noise_excess(t, torch.where(valid, sigma, 0.0), d)), 0.0)
    return w / w[valid].mean()


@torch.no_grad()
def record_clean(net, loss_v, t, clean) -> None:
    """Folds this batch's clean v-losses into the running per-bin mean (after this batch's weights are fixed). Raises
    if CLEAN_WAIT batches pass without a clean sample: the clean part cannot be estimated."""
    state = _clean.setdefault(net, {"v_clean": torch.full((T_BINS,), float("nan"), device=loss_v.device), "waited": 0})
    state["waited"] += 1
    if state["v_clean"].isnan().all() and not clean.any() and state["waited"] >= CLEAN_WAIT:
        raise ValueError(f"objective.weighting=inverse_variance needs clean (sigma = 0) samples to estimate "
                         f"Var(eps - x_0 | z_t); none in {state['waited']} batches")
    onehot = torch.nn.functional.one_hot(t_bin(t), T_BINS).to(loss_v.dtype) * clean[:, None]   # matmul: bincount
    count, total = onehot.sum(0), loss_v @ onehot                                              # is nondeterministic on CUDA
    seen = count > 0
    batch = total[seen] / count[seen]
    v_clean = state["v_clean"]
    v_clean[seen] = torch.where(v_clean[seen].isnan(), batch, RUNNING * v_clean[seen] + (1 - RUNNING) * batch)


def ambient_noising(y, sigma, t, e):
    """z_t from an observation at noise level sigma, and the unbiased velocity target."""
    t_ = bcast(t, y)
    c = (bcast(sigma, y) * (1 - t_) / t_) ** 2
    a = (1 - c).clamp_min(0).sqrt()
    z = (1 - t_) * y + t_ * a * e
    return z, a * (1 + c / ((1 - t_) * (1 - c))) * e - y


def loss(net, batch: Batch, P_mean: float, P_std: float, data_proportion: float,
         cfg_beta: float, class_dropout_prob: float, norm_p: float, norm_eps: float,
         guidance: bool, t_margin: float, nongaussian: str = "refuse", weighting: str = "none"):
    if weighting not in ("none", "inverse_variance"):
        raise ValueError(f"objective.weighting is none or inverse_variance, not {weighting!r}")
    if weighting != "none" and norm_p != 0:
        raise ValueError("objective.weighting replaces the adaptive weight: set norm_p to 0")
    if nongaussian not in ("refuse", "as_gaussian"):
        raise ValueError(f"objective.nongaussian is refuse or as_gaussian, not {nongaussian!r}")
    if nongaussian == "refuse" and batch.nongaussian is not None and batch.nongaussian.any():
        raise ValueError("samples with a non-Gaussian corruption (blur) reached the noise-robust objective, "
                         "which assumes additive Gaussian noise; set objective.nongaussian=as_gaussian to train them as Gaussian")
    y, sigma = batch.x, batch.sigma
    n, device = len(y), y.device
    labels = batch.cond if guidance else torch.full((n,), net.num_classes, device=device)
    t, r, fm_mask = sample_tr(n, P_mean, P_std, data_proportion, device)
    valid = (sigma == 0) | (t > sigma / (1 + sigma) + t_margin)
    z, v_hat = ambient_noising(y, sigma, t, torch.randn_like(y))
    v_hat = torch.where(bcast(valid, y), v_hat, 0.0)  # masked targets may be inf; keep grads finite

    with torch.no_grad():  # as in iMF, the target and the JVP tangent carry no gradient
        if guidance:
            t_min, t_max = sample_cfg_interval(n, fm_mask, device)
            omega = sample_cfg_scale(n, cfg_beta, device)
            target, v_c = guidance_fn(net, v_hat, z, t, labels, fm_mask, omega, t_min, t_max)
            labels, target = cond_drop(net, v_hat, target, labels, class_dropout_prob)
        else:
            omega = torch.ones(n, device=device)
            t_min, t_max = torch.zeros(n, device=device), torch.ones(n, device=device)
            v_c, target = v_cond_fn(net, z, t, omega, labels), v_hat
    V, v = compound(net, z, t, r, omega, t_min, t_max, labels, v_c)
    loss_u = adp_wt_fn(sq_err(V, target, batch.mask), norm_p, norm_eps)
    loss_v = adp_wt_fn(sq_err(v, target, batch.mask), norm_p, norm_eps)
    per_sample = torch.where(valid, loss_u + loss_v, 0.0)
    if weighting == "inverse_variance":   # the same weight on both terms; the state is updated after the weights
        per_sample = per_sample * inverse_variance(net, t, sigma, valid, real_entries(y, batch.mask))
        record_clean(net, loss_v.detach(), t, valid & (sigma == 0))
    return per_sample.mean(), {"valid": valid.float().mean()}
