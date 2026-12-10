"""MeanFlow (Geng et al. 2025, arXiv 2505.13447; official PyTorch code github.com/Gsunshine/py-meanflow,
`models/meanflow.py`, `models/time_sampler.py`, `training/train_loop.py`) trained on partly noisy data
with the noise-robust target of src/nrfm/objectives/noise_robust.py.

MeanFlow: (t, r) from `sample_tr_v0` (the paper's sampler), z_t = (1 - t) x + t e, v = e - x, and
u(z_t, t, h = t - r) regressed onto sg(v - (t - r) du/dt), with du/dt = d_z u . v + d_t u by one JVP
along (v, 1, 0), in fp32; squared error summed over the pixels, weighted by
1 / sg(loss + norm_eps)^norm_p, averaged over the batch. One network output (no auxiliary head).

Noise-robust: a sample observed as y = x + sigma * eta (sigma = 0 if clean) is noised to z_t with
src/nrfm/objectives/noise_robust.py's `renoise`, and its unbiased velocity v_hat (E[v_hat | z_t] =
E[e - x | z_t]) replaces v both in the target and as the JVP tangent. The target is linear in v given
z_t, so it stays unbiased under plain squared error (norm_p = 0); with norm_p > 0 its minimiser is
a loss-weighted mean. Noisy samples train only at t > sigma / (1 + sigma) + t_margin and are masked
elsewhere (counted in the batch mean as zeros). For sigma = 0 it is MeanFlow exactly. Under time-first or
rejection sampling (`train.sampling`, src/nrfm/data.py `TimeFirstSampler`, `RejectionSampler`) the batch arrives
with its times (`Batch.t`, `Batch.r`, drawn by `times`, this same sampler) and only images admissible at
them, so the objective uses those times and nothing is masked (`valid` is 1).

Augmentation (`augment`): MeanFlow's CIFAR-10 recipe, an unlabelled horizontal flip with probability
1/2 (its data transform), then EDM's AugmentPipe with `augment.pipe` (upstream: p 0.12, xflip 1e8,
yflip 0, scale 1, rotate_frac 0, aniso 1, translate_frac 1), whose labels condition the network.
`augment.noisy` says what samples with sigma > 0 or a non-Gaussian corruption get: `full` (the same
as clean samples), `flip` (the flips only, which permute pixels and so keep i.i.d. Gaussian noise
i.i.d. with the same sigma; the pipe's scaling and translation interpolate, which would change the
noise's level and correlation), or `none`.

`nongaussian`: as src/nrfm/objectives/noise_robust_imf.py (refuse, or as_gaussian).
"""

from functools import cache

import torch

from nrfm.data import Batch
from nrfm.objectives.noise_robust import renoise
from nrfm.path import admissible, bcast, sq_err


def logit_normal(n, mean, std, device, generator=None):
    return torch.sigmoid(torch.randn(n, device=device, generator=generator) * std + mean)


def sample_tr_v0(n, P_mean_t, P_std_t, P_mean_r, P_std_r, ratio, device, generator=None):
    """Upstream `sample_two_timesteps_t_r_v0`: t, r independent logit-normals, t >= r, r = t with
    probability 1 - ratio. Draws from `generator` if given, else from the global RNG."""
    t = logit_normal(n, P_mean_t, P_std_t, device, generator)
    r = logit_normal(n, P_mean_r, P_std_r, device, generator)
    t, r = torch.maximum(t, r), torch.minimum(t, r)
    return t, torch.where(torch.rand(n, device=device, generator=generator) < 1 - ratio, t, r)


def times(n, generator, P_mean_t, P_std_t, P_mean_r, P_std_r, ratio, **_):
    """The objective's (t, r) draw for the time-first and rejection samplers: `sample_tr_v0` on the CPU from `generator`.
    Takes the whole objective section and ignores the rest of it."""
    return sample_tr_v0(n, P_mean_t, P_std_t, P_mean_r, P_std_r, ratio, "cpu", generator)


@cache
def augment_pipe(**pipe):
    from nrfm.models.meanflow.augment import AugmentPipe
    return AugmentPipe(**pipe)


@torch.compiler.disable  # EDM's pipe does not trace; upstream augments outside its compiled train step
def apply_augment(x: torch.Tensor, corrupted: torch.Tensor, pipe: dict, noisy: str):
    """MeanFlow's augmentation of a batch, and the labels that condition the network."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    if noisy == "none":
        flip &= ~corrupted
    x = torch.where(bcast(flip, x), x.flip(-1), x)
    out, labels = augment_pipe(**pipe)(x)
    if noisy == "full":
        return out, labels
    # corrupted samples: the pipe's labelled x-flip only (its first label), no resampling
    xflip = (labels[:, 0] > 0) & corrupted if noisy == "flip" else torch.zeros_like(corrupted)
    kept = torch.where(bcast(xflip, x), x.flip(-1), x)
    keep_labels = torch.zeros_like(labels)
    keep_labels[:, 0] = xflip.to(labels.dtype)
    return (torch.where(bcast(corrupted, x), kept, out),
            torch.where(corrupted[:, None], keep_labels, labels))


def loss(net, batch: Batch, P_mean_t: float, P_std_t: float, P_mean_r: float, P_std_r: float, ratio: float,
         norm_p: float, norm_eps: float, t_margin: float, guidance: bool = False, augment: dict | None = None,
         nongaussian: str = "refuse"):
    if guidance:
        raise ValueError("noise_robust_mf is unconditional, as MeanFlow's CIFAR-10 model")
    if nongaussian not in ("refuse", "as_gaussian"):
        raise ValueError(f"objective.nongaussian is refuse or as_gaussian, not {nongaussian!r}")
    flagged = batch.nongaussian if batch.nongaussian is not None else torch.zeros_like(batch.sigma, dtype=torch.bool)
    if nongaussian == "refuse" and flagged.any():
        raise ValueError("samples with a non-Gaussian corruption (blur) reached the noise-robust objective, "
                         "which assumes additive Gaussian noise; set objective.nongaussian=as_gaussian to train them as Gaussian")
    y, sigma = batch.x, batch.sigma
    n, device = len(y), y.device
    aug = None
    if augment is not None:
        y, aug = apply_augment(y, (sigma > 0) | flagged, augment["pipe"], augment["noisy"])
    if batch.t is not None:  # time-first or rejection sampling: the stream drew the times and images admissible at them
        t, r = batch.t, batch.r
    else:
        t, r = sample_tr_v0(n, P_mean_t, P_std_t, P_mean_r, P_std_r, ratio, device)
    valid = admissible(sigma, t, t_margin)
    z, v_hat = renoise(y, sigma, t, torch.randn_like(y))
    v_hat = torch.where(bcast(valid, y), v_hat, 0.0)  # masked targets may be inf; keep grads finite

    with torch.autocast("cuda", enabled=False):  # the JVP and loss in fp32, as upstream
        u, du_dt = torch.func.jvp(lambda z, t, r: net(z, t, t - r, aug=aug)[0], (z, t, r),
                                  (v_hat, torch.ones_like(t), torch.zeros_like(r)))
        target = (v_hat - bcast(t - r, z) * du_dt).detach()
        err = sq_err(u, target, batch.mask)
        weighted = err / (err.detach() + norm_eps) ** norm_p
    return torch.where(valid, weighted, 0.0).mean(), {"valid": valid.float().mean(), "mse": err.mean().detach() / y[0].numel()}
