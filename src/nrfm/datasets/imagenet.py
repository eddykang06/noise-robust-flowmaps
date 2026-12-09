"""ImageNet (ILSVRC-2012) at 256 x 256 with its 1,000 class labels, in the latent space of the
SD-VAE ft-MSE, as iMF trains it (github.com/Lyy-iiis/imeanflow: utils/data_util.py, vae_util.py).

Each image is stored as its VAE posterior: the mean, normalized per channel by iMF's constants,
(mean - MEAN) / STD, as `x`, and the posterior std in the same units as `x_std`. Training draws
a fresh latent x + x_std * eps every step (`Batch.resample`), as iMF samples the posterior; there
are no flips (iMF has none). Images were ADM center-cropped to 256 before encoding.

The posteriors come precomputed from ChocolateDave/imagenet-256-sd-vae-latents (iMF's preparation:
Flax SD-VAE ft-MSE, ADM crop, unscaled mean and std; ImageNet-derived, so ImageNet's terms of use
apply). `download()` fetches it and `assemble(split)` writes the memory-mapped files below.

Corruption (src/nrfm/corrupt.py) acts on the normalized posterior mean, once per sample, and is cached
under <root>/imagenet/observed/, so each noisy sample is a fresh latent plus its own fixed noise.
`data.n` takes the first n of a seeded permutation (held in memory); null for all. The reference
for metrics is class-balanced posterior means of the validation split.
"""

import hashlib
import io
import json
import os
from dataclasses import replace
from functools import cache
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
import torch

from nrfm.config import Config
from nrfm.data import DEVICE, Batch
from nrfm.datasets import root, sha256
from nrfm.plots import image_grid

PIXELS = False  # SD-VAE latents, not pixels
ON_DEVICE = False
VAE = "stabilityai/sd-vae-ft-mse"
CACHE = "ChocolateDave/imagenet-256-sd-vae-latents"
SPLITS = {"train": "train", "val": "validation"}
MEAN = np.array([0.86488, -0.27787343, 0.21616915, 0.3738409], np.float32).reshape(4, 1, 1)  # iMF's
STD = np.array([4.85503674, 5.31922414, 3.93725398, 3.9870003], np.float32).reshape(4, 1, 1)
BATCH = 16     # latents per VAE decoder pass


@cache
def vae():
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained(VAE, cache_dir=root() / "weights").eval().to(DEVICE)


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(CACHE, repo_type="dataset", local_dir=root() / "imagenet" / "posterior",
                      allow_patterns=["data/*", "metadata/*"])


def assemble(split: str):
    """The cached posteriors of `split`, in shard order -> <root>/imagenet/{split}_x.npy,
    {split}_x_std.npy (normalized mean and std) and {split}_labels.npy (written last)."""
    files = sorted((root() / "imagenet" / "posterior" / "data").glob(f"{SPLITS[split]}-*.parquet"))
    assert files, f"no cached {split} posteriors: run `prepare_data imagenet-download`"
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    out = root() / "imagenet"
    x, x_std = (np.lib.format.open_memmap(out / f"{split}_{name}.npy", "w+", np.float32, (n, 4, 32, 32))
                for name in ("x", "x_std"))
    labels, start = [], 0
    for f in files:
        table = pq.read_table(f, columns=["image", "label"])
        posterior = table.column("image").combine_chunks().flatten().flatten().flatten().to_numpy()
        posterior = posterior.reshape(-1, 8, 32, 32)
        x[start:start + len(posterior)] = (posterior[:, :4] - MEAN) / STD
        x_std[start:start + len(posterior)] = posterior[:, 4:] / STD
        labels.append(table.column("label").to_numpy())
        start += len(posterior)
    x.flush()
    x_std.flush()
    np.save(out / f"{split}_labels.npy", np.concatenate(labels).astype(np.int64))


def load(split: str) -> Batch:
    d = root() / "imagenet"
    x, x_std = (torch.from_numpy(np.load(d / f"{split}_{name}.npy", mmap_mode="c")) for name in ("x", "x_std"))
    y = torch.from_numpy(np.load(d / f"{split}_labels.npy"))
    return Batch(x=x, sigma=torch.zeros(len(y)), cond=y, x_std=x_std, index=torch.arange(len(y)))


def build(cfg: Config, gen: torch.Generator) -> Batch:
    clean = load("train")
    if cfg.data["n"] is not None:
        clean = clean[torch.randperm(len(clean), generator=gen)[:cfg.data["n"]]]
    return clean


def reference(cfg: Config, n: int, gen: torch.Generator) -> Batch:
    """`n` seeded validation posterior means, the same number from each class (balanced, as
    iMF's FID samples), grouped by class."""
    classes = cfg.model["num_classes"]
    assert n % classes == 0, f"metric.n_samples must be a multiple of the {classes} classes"
    val = load("val")
    order = torch.randperm(len(val), generator=gen)
    labels = val.cond[order]
    keep = torch.cat([order[labels == c][:n // classes] for c in range(classes)])
    assert len(keep) == n, "some class has too few validation latents"
    return replace(val[keep], x_std=None)


def final_reference(cfg: Config) -> dict:
    """`final_eval.reference.stats`: named FID statistics, npz files under the data root holding
    `mu`, `sigma` (ADM's reference batch) or `ref_mu`, `ref_sigma` (iMF's), the first primary;
    `final_eval.reference.images`: a reference image batch (`arr_0`, uint8 NHWC; ADM's) whose
    features precision/recall use, as ADM's evaluator does."""
    from nrfm.metrics import FEATURES
    ref, stats, source = cfg.final_eval["reference"], {}, {}
    for name, file in ref["stats"].items():
        z = np.load(root() / file)
        key = "" if "mu" in z.files else "ref_"
        stats[name] = (z[key + "mu"].astype(np.float64), z[key + "sigma"].astype(np.float64))
        source[name] = {"file": file, "sha256": sha256(root() / file)}
    images = np.load(root() / ref["images"])["arr_0"]
    feats, _ = FEATURES[cfg.metric["features"]](torch.from_numpy(images).permute(0, 3, 1, 2))
    source["images"] = {"file": ref["images"], "sha256": sha256(root() / ref["images"])}
    return {"stats": stats, "features": feats, "source": source,
            "shape": (cfg.model["in_channels"], cfg.model["input_size"], cfg.model["input_size"])}


@torch.no_grad()
def to_images(x: torch.Tensor) -> torch.Tensor:
    """Normalized latents -> uint8 images on the host, undoing iMF's normalization before decoding
    and quantizing as iMF does (utils/sample_util.py: clip(127.5 x + 128, 0, 255), truncated), BATCH
    latents at a time, so device memory holds one chunk (50k decoded float images would take 39 GB)."""
    mean, std = (torch.from_numpy(a).to(DEVICE) for a in (MEAN, STD))
    quantize = lambda images: (127.5 * images + 128).clamp(0, 255).to(torch.uint8).cpu()
    return torch.cat([quantize(vae().decode(z.to(DEVICE).float() * std + mean).sample) for z in x.split(BATCH)])


def center_crop(raw: bytes, size: int = 256) -> np.ndarray:
    """ADM's center_crop_arr (guided-diffusion), as iMF's preparation: halve by box filter while
    the short side is at least twice `size`, bicubic to `size`, center crop; uint8 HWC."""
    from PIL import Image
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    while min(*image.size) >= 2 * size:
        image = image.resize(tuple(x // 2 for x in image.size), resample=Image.BOX)
    scale = size / min(*image.size)
    image = image.resize(tuple(round(x * scale) for x in image.size), resample=Image.BICUBIC)
    arr = np.array(image)
    top, left = (arr.shape[0] - size) // 2, (arr.shape[1] - size) // 2
    return arr[top:top + size, left:left + size]


def real(split: str, start: int = 0):
    """The split's raw images (ILSVRC/imagenet-1k Parquet under <root>/imagenet/hf), center-cropped,
    one chunk per shard in shard order, from shard `start` on."""
    with Pool(len(os.sched_getaffinity(0))) as pool:
        for f in shards(split)[start:]:
            raw = [r["bytes"] for r in pq.read_table(f, columns=["image"]).column("image").to_pylist()]
            yield torch.from_numpy(np.stack(pool.map(center_crop, raw, 64))).permute(0, 3, 1, 2)


def shards(split: str) -> list:
    files = sorted((root() / "imagenet" / "hf" / "data").glob(f"{SPLITS[split]}-*.parquet"))
    assert files, f"no raw {split} shards under {root() / 'imagenet' / 'hf'}"
    return files


def nn_features(cfg: Config, observed: Batch, features: str) -> torch.Tensor:
    """`features` of the raw training images of `observed`'s rows (`index`), for nearest-neighbour
    similarity: every training image's features are computed once from the raw shards (`real`) and
    cached under <root>/imagenet/nn/, keyed by the shards (names, sizes) and the feature extractor;
    the latent cache's rows follow the same shard order (checked when it was assembled)."""
    from nrfm.similarity import DINOV2, cached_features
    key = json.dumps([[f.name, f.stat().st_size] for f in shards("train")] + [features, DINOV2])
    path = root() / "imagenet" / "nn" / f"{features}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.npy"
    return torch.from_numpy(np.asarray(cached_features(lambda start: real("train", start), features, path,
                                                     len(np.load(root() / "imagenet" / "train_labels.npy", mmap_mode="r")))[observed.index.numpy()]))


def figure(cfg: Config, data: Batch, ref: Batch, generated: dict, path):
    image_grid(to_images(ref.x[:8]), {k: to_images(x[:8]) for k, x in generated.items()}, path)
