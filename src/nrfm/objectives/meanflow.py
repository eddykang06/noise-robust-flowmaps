"""MeanFlow (Geng et al. 2025, arXiv 2505.13447; official code github.com/Gsunshine/py-meanflow) on the imfDiT, for the
Hagen learnability pilot (brief 2026-12-08; pilot branch only, not main). Ported from the ambient MeanFlow objective
removed from main in #20 (745423e^:src/objectives/ambient_mf.py), without its CIFAR augmentation.

(t, r) from the paper's sampler (t, r independent logit-normals, t >= r, r = t with probability 1 - ratio),
z_t = (1 - t) y + t e, v = e - y; u(z_t, t, h = t - r) regressed onto sg(v - (t - r) du/dt), du/dt = d_z u . v + d_t u by
one JVP along (v, 1, 0), in fp32; squared error summed over the pixels, weighted by 1 / sg(err + norm_eps)^norm_p,
averaged over the batch. Only the u head is trained (MeanFlow has one output). The imfDiT is called unconditionally:
guidance scale 1, interval [0, 1], the null class. Noisy samples (sigma > 0) use the ambient target of
noise_robust_imf and train only at t > sigma / (1 + sigma) + t_margin; for sigma = 0 this is MeanFlow exactly.
"""

import torch

from nrfm.data import Batch
from nrfm.objectives.noise_robust_imf import ambient_noising
from nrfm.path import bcast, sq_err


def sample_tr(n, P_mean_t, P_std_t, P_mean_r, P_std_r, ratio, device):
    t = torch.sigmoid(torch.randn(n, device=device) * P_std_t + P_mean_t)
    r = torch.sigmoid(torch.randn(n, device=device) * P_std_r + P_mean_r)
    t, r = torch.maximum(t, r), torch.minimum(t, r)
    return t, torch.where(torch.rand(n, device=device) < 1 - ratio, t, r)


def loss(net, batch: Batch, P_mean_t: float, P_std_t: float, P_mean_r: float, P_std_r: float, ratio: float,
         norm_p: float, norm_eps: float, t_margin: float, guidance: bool = False):
    if guidance:
        raise ValueError("meanflow is unconditional, as MeanFlow's unguided model")
    y, sigma = batch.x, batch.sigma
    n, device = len(y), y.device
    t, r = sample_tr(n, P_mean_t, P_std_t, P_mean_r, P_std_r, ratio, device)
    valid = (sigma == 0) | (t > sigma / (1 + sigma) + t_margin)
    z, v = ambient_noising(y, sigma, t, torch.randn_like(y))
    v = torch.where(bcast(valid, y), v, 0.0)
    ones, zeros = torch.ones(n, device=device), torch.zeros(n, device=device)
    null = torch.full((n,), net.num_classes, device=device)
    with torch.autocast("cuda", enabled=False):   # the JVP and loss in fp32, as upstream
        u, du_dt = torch.func.jvp(lambda z, t, r: net(z, t, t - r, ones, zeros, ones, null)[0], (z, t, r),
                                  (v, torch.ones_like(t), torch.zeros_like(r)))
        target = (v - bcast(t - r, z) * du_dt).detach()
        err = sq_err(u, target, batch.mask)
        weighted = err / (err.detach() + norm_eps) ** norm_p
    return torch.where(valid, weighted, 0.0).mean(), {"valid": valid.float().mean(), "mse": err.mean().detach() / y[0].numel()}
