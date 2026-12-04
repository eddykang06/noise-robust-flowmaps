"""Noise-level annotation for a non-Gaussian corruption, after Ambient Diffusion Omni (Daras et al.
2025, arXiv 2506.10038, Sec. 3.1): how much Gaussian noise must be added to a corrupted (e.g. blurred)
sample before it cannot be told from a clean one. The classifier estimates no noise in the data.

A binary classifier c(z_t, t) is trained to tell clean samples (label 1) from corrupted ones (label 0),
drawn 50/50, each moved to the flow path z_t = (1 - t) x + t e at a time t drawn as the flow-map
objective draws its times (`draw_t`), with t an input. A corrupted sample's
level is the first t of an increasing grid at which c's "clean" probability, averaged over `draws`
noise draws, exceeds `threshold`, as sigma = t / (1 - t) (src/path.py: noise_level): y + sigma * eta,
rescaled by 1 / (1 + sigma), is z_t. Samples that never cross take the grid's last level, `crossed` False.

The network is the first half of the flow map's network (`model` section), pooled and normalized
to one logit. For MeanFlow's U-Net (`mf_unet`) it is its encoder, as Ambient Omni's "Half-UNet": the
time mapping with t in the t slot and h = 0, and every encoder block, without augmentation labels; the
last feature map is average-pooled. For imfDiT it is its patch embedder and conditioning tokens, t
through the time embedder that carries h = t - r in the flow map, the null class, guidance scale 1 and
interval [0, 1], and the first depth / 2 transformer blocks of the u-path (the shared blocks, then
u-head blocks), the image tokens mean-pooled.
"""

import math

import torch
from torch import nn

from src.config import kwargs
from src.data import Batch
from src.models import MODELS, imfDiT
from src.models.meanflow import CONFIG as UNET_CONFIG
from src.models.meanflow.unet import SongUNet, UNetBlock
from src.objectives.imf import sample_tr
from src.path import interpolate, noise_level


class Classifier(nn.Module):
    def __init__(self, model: dict):
        super().__init__()
        options = kwargs(model)
        if model["name"] == "mf_unet":
            self.unet = SongUNet(**UNET_CONFIG, dropout=options.get("dropout", 0.0), augment_dim=0)
            del self.unet.dec   # the encoder half
            width = [b for b in self.unet.enc.values() if isinstance(b, UNetBlock)][-1].out_channels
        else:
            full = {**MODELS[model["name"]].keywords, **options}
            self.backbone = imfDiT.imfDiT(**{**full, "depth": full["depth"] // 2, "aux_head_depth": 0})
            del self.backbone.u_final_layer, self.backbone.v_final_layer   # pooled to a logit instead
            width = self.backbone.hidden_size
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def unet_features(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """SongUNet.forward's mapping and encoder (upstream unet.py), at (t, h = 0), average-pooled."""
        u = self.unet
        emb = [u.map_noise(s) for s in (t, torch.zeros_like(t))]
        emb = torch.cat([e.reshape(e.shape[0], 2, -1).flip(1).reshape(*e.shape) for e in emb], dim=1)  # swap sin/cos
        emb = nn.functional.silu(u.map_layer1(nn.functional.silu(u.map_layer0(emb))))
        x = z
        for block in u.enc.values():  # standard encoder: no aux branches
            x = block(x, emb) if isinstance(block, UNetBlock) else block(x)
        return x.mean((2, 3))

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "unet"):
            return self.head(self.norm(self.unet_features(z, t))).squeeze(1)
        b, zero, one = self.backbone, torch.zeros_like(t), torch.ones_like(t)
        seq = b._build_sequence(z, t, one, zero, one, torch.full_like(t, b.num_classes, dtype=torch.long))
        for block in b.shared_blocks:
            seq = block(seq, b.rope_freqs)
        return self.head(self.norm(seq[:, b.prefix_tokens:].mean(1))).squeeze(1)


def pools(data: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices of the clean and of the corrupted samples (sigma > 0 or non-Gaussian)."""
    corrupted = data.sigma > 0
    if data.nongaussian is not None:
        corrupted |= data.nongaussian
    return torch.nonzero(~corrupted).squeeze(1), torch.nonzero(corrupted).squeeze(1)


def draw_batch(data: Batch, clean, corrupted, n: int, gen: torch.Generator, device):
    """n // 2 clean and n - n // 2 corrupted samples, uniformly from each pool; labels 1 for clean."""
    half = n // 2
    i = torch.cat([clean[torch.randint(len(clean), (half,), generator=gen)],
                   corrupted[torch.randint(len(corrupted), (n - half,), generator=gen)]])
    label = torch.cat([torch.ones(half), torch.zeros(n - half)])
    return data.x[i].to(device), label.to(device)


def draw_t(objective: dict, n: int, device) -> torch.Tensor:
    """t as the flow-map objective draws it: MeanFlow's v0 sampler (ambient_mf) or iMF's (global RNG)."""
    o = objective
    if o["name"] == "ambient_mf":
        from src.objectives.ambient_mf import sample_tr_v0
        return sample_tr_v0(n, o["P_mean_t"], o["P_std_t"], o["P_mean_r"], o["P_std_r"], o["ratio"], device)[0]
    return sample_tr(n, o["P_mean"], o["P_std"], o["data_proportion"], device)[0]


def step_loss(net, x, label, objective: dict):
    """BCE of the classifier on x moved to the flow path at the objective's times (global RNG)."""
    t = draw_t(objective, len(x), x.device)
    logit = net(interpolate(x, torch.randn_like(x), t), t)
    loss = nn.functional.binary_cross_entropy_with_logits(logit, label)
    return loss, logit, t


def accuracy_by_t(logit, label, t, edges=(0.0, 1 / 3, 2 / 3, 1.0)) -> dict:
    """Accuracy overall and within bins of t (a classifier at chance, 0.5, cannot tell the two apart)."""
    right = ((logit > 0).float() == label).float()
    out = {"acc": right.mean().item()}
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (t >= lo) & (t < hi)
        if inside.any():
            out[f"acc_t{lo:.2f}-{hi:.2f}"] = right[inside].mean().item()
    return out


def grid(annotate: dict) -> torch.Tensor:
    """The increasing grid of times 0, t_step, ..., up to t_max."""
    return torch.arange(0, round(annotate["t_max"] / annotate["t_step"]) + 1, dtype=torch.float64) * annotate["t_step"]


@torch.no_grad()
def annotate_levels(net, x: torch.Tensor, ts: torch.Tensor, draws: int, threshold: float, batch: int,
                    gen: torch.Generator, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For each sample of x, the first t of `ts` at which the mean "clean" probability over `draws`
    noise draws exceeds `threshold`. Returns (t, crossed, the mean probability at the last t tried);
    a sample that never crosses gets ts[-1]. Sweeps upward, `batch` samples at a time, stopping each
    sample at its crossing."""
    level = torch.full((len(x),), ts[-1].item(), dtype=torch.float64)
    crossed, last = torch.zeros(len(x), dtype=torch.bool), torch.zeros(len(x))
    for start in range(0, len(x), batch):
        chunk = x[start:start + batch].to(device)
        active = torch.arange(len(chunk), device=device)
        for t in ts.tolist():
            xr = chunk[active].repeat_interleave(draws, 0)
            tt = torch.full((len(xr),), t, device=device, dtype=xr.dtype)
            e = torch.randn(xr.shape, generator=gen, device=device)
            p = torch.sigmoid(net(interpolate(xr, e, tt), tt)).view(-1, draws).mean(1)
            last[start + active.cpu()] = p.cpu()
            hit = p > threshold
            done = (start + active[hit]).cpu()
            level[done], crossed[done] = t, True
            active = active[~hit]
            if not len(active):
                break
    return level, crossed, last


def summary(sigma: torch.Tensor, crossed: torch.Tensor, bins: int = 40) -> dict:
    """Mean, quantiles and histogram of the assigned levels sigma, and how many never crossed."""
    finite = sigma[torch.isfinite(sigma)]
    hist = torch.histogram(finite.float(), bins=bins)
    return {"n": len(sigma), "mean_sigma": finite.mean().item(), "median_sigma": finite.median().item(),
            "quantiles": {q: finite.quantile(q).item() for q in (0.05, 0.25, 0.75, 0.95)},
            "n_zero": int((sigma == 0).sum()), "n_never_crossed": int((~crossed).sum()),
            "histogram": {"counts": hist.hist.long().tolist(), "edges": hist.bin_edges.tolist()}}


def to_sigma(t: torch.Tensor) -> torch.Tensor:
    return torch.where(t < 1, noise_level(t), torch.full_like(t, math.inf))
