"""iMF trained on partly noisy data with the noise-robust target (src/nrfm/objectives/noise_robust.py): the exact training on Gaussian-noisy
data of Daras et al., "Consistent Diffusion Meets Tweedie" (ICML 2024), for t above a sample's
noise level, applied to the iMF velocity regression. Its consistency loss for lower t is not
used: noisy samples are skipped there and clean samples cover those times.

A sample observed as y = x_0 + sigma * eta (sigma = 0 if clean) sits at path time
t_sigma = sigma / (1 + sigma). For t > t_sigma it is renoised to the same marginal as clean
data, tilde x_t = (1 - t) y + t sqrt(1 - c_t) xi with c_t = sigma^2 (1 - t)^2 / t^2. Then
x_hat = (y - c_t tilde x_t / (1 - t)) / (1 - c_t) satisfies E[x_hat | tilde x_t] = E[x_0 | x_t = tilde x_t], so
v_hat = (tilde x_t - x_hat) / t is an unbiased target for the velocity and replaces eps - x_0 in
the iMF loss, whose minimiser it leaves unchanged under plain squared error
(norm_p = 0; adaptive weighting makes the minimiser a loss-weighted mean).
Expanding tilde x_t, the target is v_hat = sqrt(1 - c_t) (1 + c_t / ((1 - t)(1 - c_t))) xi - y, computed in that
form to avoid cancellation at small t. Noisy samples with t <= t_sigma + t_margin are masked out
(the target's variance grows as 1 / (1 - c_t)).
For sigma = 0 everything reduces to iMF. Under time-first or rejection sampling (`train.sampling`,
src/nrfm/data.py `TimeFirstSampler`, `RejectionSampler`) the batch arrives with its times (`Batch.t`, `Batch.r`,
drawn by `times`, iMF's sampler) and only samples admissible at them, so the objective uses those times and
nothing is masked (`valid` is 1).

Samples a non-Gaussian corruption touched (`Batch.nongaussian`: blur) are refused unless
`nongaussian: as_gaussian`, which trains them as if their observation were Gaussian noise of their
recorded sigma: as clean at sigma 0 (blur treated as clean), or above their level with the Gaussian
target (Ambient Omni's front end: blur plus Gaussian noise at an annotated level). This is the
experiment, not a correction: the target is unbiased only for Gaussian observations.

`guidance=True` trains class-conditionally as iMF does (src/nrfm/objectives/imf.py), with v_hat in
place of eps - x_0: the guided target is v_hat + (1 - 1/omega)(v_cond - v_uncond). The guidance term
is the network's own prediction at tilde x_t, so E[target | tilde x_t] is iMF's guided target and the
noise-robust target stays unbiased; noisy samples still train only above their noise level.
"""

import torch

from nrfm.data import Batch
from nrfm.objectives.imf import (adp_wt_fn, compound, cond_drop, fm_prefix, guidance_fn, sample_cfg_interval,
                                sample_cfg_scale, sample_tr, v_cond_fn)
from nrfm.objectives.noise_robust import renoise
from nrfm.path import admissible, bcast, sq_err


def times(n, generator, P_mean, P_std, data_proportion, **_):
    """The objective's (t, r) draw for the time-first and rejection samplers: iMF's `sample_tr` on the CPU from `generator`
    (the flow-matching prefix is the batch's first `data_proportion`, as always). Takes the whole objective
    section and ignores the rest of it."""
    t, r, _ = sample_tr(n, P_mean, P_std, data_proportion, "cpu", generator)
    return t, r


def loss(net, batch: Batch, P_mean: float, P_std: float, data_proportion: float,
         cfg_beta: float, class_dropout_prob: float, norm_p: float, norm_eps: float,
         guidance: bool, t_margin: float, nongaussian: str = "refuse"):
    if nongaussian not in ("refuse", "as_gaussian"):
        raise ValueError(f"objective.nongaussian is refuse or as_gaussian, not {nongaussian!r}")
    if nongaussian == "refuse" and batch.nongaussian is not None and batch.nongaussian.any():
        raise ValueError("samples with a non-Gaussian corruption (blur) reached the noise-robust objective, "
                         "which assumes additive Gaussian noise; set objective.nongaussian=as_gaussian to train them as Gaussian")
    y, sigma = batch.x, batch.sigma
    n, device = len(y), y.device
    labels = batch.cond if guidance else torch.full((n,), net.num_classes, device=device)
    if batch.t is not None:  # time-first or rejection sampling: the stream drew the times and samples admissible at them
        t, r, fm_mask = batch.t, batch.r, fm_prefix(n, data_proportion, device)
    else:
        t, r, fm_mask = sample_tr(n, P_mean, P_std, data_proportion, device)
    valid = admissible(sigma, t, t_margin)
    z, v_hat = renoise(y, sigma, t, torch.randn_like(y))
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
    return per_sample.mean(), {"valid": valid.float().mean()}
