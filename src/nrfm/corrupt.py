"""Corruption: one step for every dataset (`corrupt`, called by training.build_dataset).

A `corruption` config is `clean_frac` (the share of samples left clean) and `ops`, applied in order
to the other samples, each a dict with a `name` from `OPS` and its arguments. With `split` (a file
under the data root from `save_split`: a fixed, e.g. class-stratified, choice of the clean samples),
the corrupted samples are the split's instead of a draw from the generator; `clean_frac` must match it.
- `additive`: zero-mean noise of std `sigma` per coordinate, `noise: gaussian | uniform | laplace`
  (uniform on [-sqrt 3, sqrt 3] sigma, Laplace of scale sigma / sqrt 2); `sigma` fixed, `var_max` for
  sigma^2 ~ U[0, var_max] per sample, or `levels`, a file under the data root of per-sample sigma
  indexed by training-set position (scripts/tools/omni_classifier.py annotate). Adds to `Batch.sigma` in
  quadrature (recorded as if Gaussian also for uniform and Laplace noise). With `seed`, sample i's unit
  noise comes from its own generator, seeded by (seed, i), as the quantile transform of the same
  uniforms for every `noise`: corruptions with one seed share each sample's draw whatever the split,
  the other ops or the level, and Gaussian, uniform and Laplace noise are monotone maps of one another.
  Without `seed` the noise is drawn from the build's generator.
- `blur`: Gaussian blur of pixel-space images [B, C, H, W] (a dataset with PIXELS = True), width `sigma_px` fixed or a [lo, hi] range drawn
  per sample; kernel 2 ceil(3 sigma_max) + 1, reflect padding (as torchvision's gaussian_blur).
  Not Gaussian noise: marks the samples in `Batch.nongaussian`.
`ops: []` is no corruption. Datasets whose noise is in the data (some sigma > 0) need `ops: []`.
Samples are corrupted in chunks of CHUNK from the build's generator; training.build_dataset caches
the corrupted `x` of datasets not held on the device (`ON_DEVICE = False`). `levels` runs the same
corruption on samples with their coordinates cut away: the levels and flags it would assign, and
no noise drawn, added or loaded (the time-matched clean control, `data.phantom_noisy`).
"""

import json
import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nrfm.data import Batch

CHUNK = 4096


U_MIN = 2.0 ** -53  # smallest uniform passed to a quantile: keeps the Gaussian and Laplace draws finite

# Unit-variance quantile functions of u ~ U(0, 1) (float64).
QUANTILES = {
    "gaussian": lambda u: torch.where(u > 0.5, -torch.special.ndtri(1 - u), torch.special.ndtri(u)),  # 1 - u exact
    "uniform": lambda u: 3 ** 0.5 * (2 * u - 1),
    "laplace": lambda u: -(u - 0.5).sign() * (1 - 2 * (u - 0.5).abs()).log() / 2 ** 0.5,
}


def root() -> Path:
    from nrfm.datasets import root
    return root()


@cache
def load_levels(path: str) -> dict:
    """A levels file (scripts/tools/omni_classifier.py annotate): per-sample `sigma` and the `noisy` mask it annotated."""
    return torch.load(root() / path)


def seeded_uniforms(seed: int, idx: torch.Tensor, shape: tuple) -> torch.Tensor:
    """U(0, 1) of `shape` per sample, from a generator seeded by (seed, sample index) alone."""
    out = torch.empty((len(idx), *shape), dtype=torch.float64)
    for k, i in enumerate(idx.tolist()):
        out[k] = torch.rand(shape, generator=torch.Generator().manual_seed(seed * 2 ** 32 + i), dtype=torch.float64)
    return out.clamp_min(U_MIN)


def additive(batch: Batch, gen: torch.Generator, noise: str, sigma: float | None = None,
             var_max: float | None = None, levels: str | None = None, seed: int | None = None,
             idx: torch.Tensor | None = None) -> Batch:
    """`idx`: the samples' positions in the training set (passed by `corrupt`), for `levels` and `seed`."""
    n = len(batch)
    if sum(v is not None for v in (sigma, var_max, levels)) != 1:
        raise ValueError("additive takes exactly one of sigma, var_max and levels")
    if levels is not None:
        lv = load_levels(levels)
        if not lv["noisy"][idx].all():
            raise ValueError(f"{levels} has no level for some corrupted samples: annotate this split")
        s = lv["sigma"][idx].float()
    elif var_max is not None:
        s = (var_max * torch.rand(n, generator=gen)).sqrt()
    else:
        s = torch.full((n,), float(sigma))
    if seed is not None:
        unit = QUANTILES[noise](seeded_uniforms(seed, idx, tuple(batch.x.shape[1:]))).to(batch.x.dtype)
    else:
        unit = {"gaussian": lambda: torch.randn(batch.x.shape, generator=gen),
                "uniform": lambda: 3 ** 0.5 * (2 * torch.rand(batch.x.shape, generator=gen) - 1),
                "laplace": lambda: QUANTILES["laplace"](torch.rand(batch.x.shape, generator=gen, dtype=torch.float64)
                                                        .clamp_min(U_MIN)).to(batch.x.dtype)}[noise]()
    x = batch.x + s.view(-1, *[1] * (batch.x.ndim - 1)) * unit
    return replace(batch, x=x, sigma=(batch.sigma ** 2 + s ** 2).sqrt())


def blur(batch: Batch, gen: torch.Generator, sigma_px, idx: torch.Tensor | None = None) -> Batch:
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


def save_split(path: Path, labels: torch.Tensor, clean_frac: float, seed: int):
    """A class-stratified split: in each class, the first round(clean_frac * size) of a seeded
    permutation stay clean. Writes {seed, clean_frac, clean, noisy} (training-set indices) as JSON."""
    gen, noisy = torch.Generator().manual_seed(seed), torch.ones(len(labels), dtype=torch.bool)
    for c in labels.unique().tolist():
        members = torch.nonzero(labels == c).squeeze(1)
        members = members[torch.randperm(len(members), generator=gen)]
        noisy[members[:round(clean_frac * len(members))]] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": seed, "clean_frac": clean_frac, "stratified": "class",
                                "clean": torch.nonzero(~noisy).squeeze(1).tolist(),
                                "noisy": torch.nonzero(noisy).squeeze(1).tolist()}))


def load_split(corruption: dict, n: int) -> torch.Tensor:
    """The noisy mask of `corruption["split"]`, checked against the data size and `clean_frac`."""
    split = json.loads((root() / corruption["split"]).read_text())
    if sorted(split["clean"] + split["noisy"]) != list(range(n)):
        raise ValueError(f"{corruption['split']} is not a split of these {n} samples")
    noisy = torch.zeros(n, dtype=torch.bool)
    noisy[split["noisy"]] = True
    if split["clean_frac"] != corruption["clean_frac"]:
        raise ValueError(f"{corruption['split']} keeps {split['clean_frac']} clean, the config {corruption['clean_frac']}")
    return noisy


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
    split = load_split(corruption, len(data)) if corruption.get("split") else None
    for i in range(0, len(data), CHUNK):
        part = Batch(x=data.x[i:i + CHUNK].clone(), sigma=torch.zeros(len(data.x[i:i + CHUNK])))
        noisy = (split[i:i + len(part)] if split is not None
                 else torch.rand(len(part), generator=gen) >= corruption["clean_frac"])
        idx = torch.arange(i, i + len(part))[noisy]
        sub = replace(part[noisy], nongaussian=torch.zeros(int(noisy.sum()), dtype=torch.bool))
        for op in ops:
            sub = OPS[op["name"]](sub, gen, idx=idx, **{k: v for k, v in op.items() if k != "name"})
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


def levels(data: Batch, corruption: dict, gen: torch.Generator) -> Batch:
    """The levels and flags `corrupt` would give `data`, without its noise: `corrupt` on the samples with their
    coordinates cut away (x[:, :0]), so the split or the `clean_frac` draws, each op's sigma (fixed, from a
    `levels` file, or drawn) and the flags go exactly as in `corrupt`, but no noise is drawn, added, stored
    or loaded. Returns `data` with that `sigma` and `nongaussian`, its x untouched (clean). Additive ops with
    `seed` only: blur needs the pixels and assigns no level, and unseeded noise is drawn from the generator, which
    the skipped draws would then leave in another state for the `clean_frac` and `var_max` draws after them."""
    for op in corruption["ops"]:
        if op["name"] in PIXEL_OPS:
            raise ValueError(f"levels without pixels: {op['name']} needs the pixels and assigns no level")
        if op.get("seed") is None:
            raise ValueError("levels without pixels: every additive op needs seed (unseeded noise comes from the generator)")
    labels = corrupt(replace(data, x=data.x[:, :0]), corruption, gen)
    return replace(data, sigma=labels.sigma, nongaussian=labels.nongaussian)
