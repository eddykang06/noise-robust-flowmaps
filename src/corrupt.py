"""Corruption: one step for every dataset (`corrupt`, called by training.build_dataset).

A `corruption` config is `clean_frac` (the share of samples left clean) and `ops`, applied in order
to the other samples, each a dict with a `name` from `OPS` and its arguments:
- `additive`: zero-mean noise of std `sigma` per coordinate, `noise: gaussian | uniform` (uniform on
  [-sqrt 3, sqrt 3] sigma); `sigma` fixed, or `var_max` for sigma^2 ~ U[0, var_max] per sample. Adds
  to `Batch.sigma` in quadrature (recorded as if Gaussian also for uniform noise).
- `blur`: Gaussian blur of pixel-space images [B, C, H, W] (a dataset with PIXELS = True), width `sigma_px` fixed or a [lo, hi] range drawn
  per sample; kernel 2 ceil(3 sigma_max) + 1, reflect padding (as torchvision's gaussian_blur).
  Not Gaussian noise: marks the samples in `Batch.nongaussian`.
`ops: []` is no corruption. Datasets whose noise is in the data (some sigma > 0) need `ops: []`.
Samples are corrupted in chunks of CHUNK from the build's generator; training.build_dataset caches
the corrupted `x` of datasets not held on the device (`ON_DEVICE = False`).
"""

import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from src.data import Batch

CHUNK = 4096


def additive(batch: Batch, gen: torch.Generator, noise: str, sigma: float | None = None,
             var_max: float | None = None) -> Batch:
    n = len(batch)
    s = torch.full((n,), float(sigma)) if var_max is None else (var_max * torch.rand(n, generator=gen)).sqrt()
    unit = {"gaussian": lambda: torch.randn(batch.x.shape, generator=gen),
            "uniform": lambda: 3 ** 0.5 * (2 * torch.rand(batch.x.shape, generator=gen) - 1)}[noise]()
    x = batch.x + s.view(-1, *[1] * (batch.x.ndim - 1)) * unit
    return replace(batch, x=x, sigma=(batch.sigma ** 2 + s ** 2).sqrt())


def blur(batch: Batch, gen: torch.Generator, sigma_px) -> Batch:
    x = batch.x
    if x.ndim != 4:
        raise ValueError(f"blur needs images [B, C, H, W], got shape {tuple(x.shape)}")
    n, c, h, w = x.shape
    lo, hi = (sigma_px, sigma_px) if isinstance(sigma_px, (int, float)) else sigma_px
    s = lo + (hi - lo) * torch.rand(n, generator=gen)
    half = math.ceil(3 * hi)
    grid = torch.arange(-half, half + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (grid / s[:, None]) ** 2)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(c, 0)            # [n * c, 2 half + 1]
    y = F.pad(x.reshape(1, n * c, h, w), (half, half, half, half), mode="reflect")
    y = F.conv2d(y, k[:, None, None, :], groups=n * c)                  # along W
    y = F.conv2d(y, k[:, None, :, None], groups=n * c)                  # along H
    return replace(batch, x=y.reshape(n, c, h, w), nongaussian=torch.ones(n, dtype=torch.bool))


OPS = {"additive": additive, "blur": blur}
PIXEL_OPS = {"blur"}  # meaningful only on pixel-space images (a dataset's PIXELS)


def corrupt(data: Batch, corruption: dict, gen: torch.Generator, cache=None, pixels: bool = True) -> Batch:
    """Corrupts all but a `clean_frac` share of `data` with `ops`, CHUNK samples at a time. With
    `cache` (a directory), the corrupted x is memory-mapped there, reused if complete. `pixels`:
    whether `data.x` are pixel-space images (the dataset's PIXELS); pixel-only ops refuse other data."""
    ops = corruption["ops"]
    if not ops:
        return data
    if not pixels and (bad := [op["name"] for op in ops if op["name"] in PIXEL_OPS]):
        raise ValueError(f"{bad} need pixel-space images; this dataset's data are not (e.g. SD-VAE latents)")
    if (data.sigma > 0).any():
        raise ValueError("this dataset's noise is in the data (sigma > 0): set corruption.ops to []")
    if cache is not None and (cache / "sigma.npy").exists():
        return replace(data, x=torch.from_numpy(np.load(cache / "x.npy", mmap_mode="c")),
                       sigma=torch.from_numpy(np.load(cache / "sigma.npy")),
                       nongaussian=torch.from_numpy(np.load(cache / "nongaussian.npy")))
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        x = np.lib.format.open_memmap(cache / "x.npy", "w+", np.float32, tuple(data.x.shape))
    else:
        x = torch.empty(data.x.shape, dtype=data.x.dtype)
    sigma, nongaussian = torch.zeros(len(data)), torch.zeros(len(data), dtype=torch.bool)
    for i in range(0, len(data), CHUNK):
        part = Batch(x=data.x[i:i + CHUNK].clone(), sigma=torch.zeros(len(data.x[i:i + CHUNK])))
        noisy = torch.rand(len(part), generator=gen) >= corruption["clean_frac"]
        sub = replace(part[noisy], nongaussian=torch.zeros(int(noisy.sum()), dtype=torch.bool))
        for op in ops:
            sub = OPS[op["name"]](sub, gen, **{k: v for k, v in op.items() if k != "name"})
        part.x[noisy] = sub.x
        x[i:i + len(part)] = part.x.numpy() if cache is not None else part.x
        sigma[i:i + len(part)][noisy] = sub.sigma
        nongaussian[i:i + len(part)][noisy] = sub.nongaussian
    if cache is not None:
        x.flush()
        np.save(cache / "nongaussian.npy", nongaussian.numpy())
        np.save(cache / "sigma.npy", sigma.numpy())   # written last: marks the cache complete
        x = torch.from_numpy(np.load(cache / "x.npy", mmap_mode="c"))
    return replace(data, x=x, sigma=sigma, nongaussian=nongaussian)
