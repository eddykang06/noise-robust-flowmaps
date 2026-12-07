"""Nearest-neighbour similarity, model-agnostic: for each sample, the cosine similarity to its
nearest neighbour in a reference set (and that neighbour's index), by exact search on features
from `NN_FEATURES`. It takes plain tensors, so it scores samples from any model against any
reference (scripts/eval/nn_similarity.py).

Features: `raw`, the flattened values (vectors, or images as pixels); `dinov2`, the class-token
embedding of DINOv2 ViT-L/14 (facebookresearch/dinov2 at a pinned commit) for uint8 images
[B, C, H, W], C = 1 or 3, resized to 224 x 224 (bicubic, antialiased) and ImageNet-normalized.
"""

import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn.functional as F

from nrfm.data import DEVICE

DINOV2 = "9c7e3245797cf7be5b5729445a4af1272bd610df"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@cache
def dinov2():
    """DINOv2 ViT-L/14 from the pinned commit's source (torch.hub resolves only branches and tags, so
    the commit's archive is fetched once into <root>/weights/hub and loaded locally)."""
    from nrfm.datasets import root
    hub = root() / "weights" / "hub"
    code = hub / f"dinov2-{DINOV2}"
    if not code.is_dir():
        hub.mkdir(parents=True, exist_ok=True)
        archive = hub / f"dinov2-{DINOV2}.zip"
        urllib.request.urlretrieve(f"https://github.com/facebookresearch/dinov2/archive/{DINOV2}.zip", archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(hub)
        archive.unlink()
    torch.hub.set_dir(hub)
    return torch.hub.load(str(code), "dinov2_vitl14", source="local").eval().to(DEVICE)


@torch.no_grad()
def dinov2_features(images: torch.Tensor) -> torch.Tensor:
    mean, std = (torch.tensor(v, device=DEVICE).view(1, 3, 1, 1) for v in (MEAN, STD))
    out = []
    for chunk in images.split(256):
        x = chunk.to(DEVICE).float().div(255).expand(-1, 3, -1, -1)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        out.append(dinov2()((x - mean) / std).float().clone())  # the class token is a view of all tokens: copy it
    return torch.cat(out)


NN_FEATURES = {"raw": lambda x: x.flatten(1).float().to(DEVICE), "dinov2": dinov2_features}


@torch.no_grad()
def nearest(s: torch.Tensor, reference, batch: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact cosine nearest neighbours of feature rows `s` among `reference` (a tensor of features, or
    an iterable of feature chunks, indexed in order): the largest similarity and its index."""
    s = F.normalize(s.to(DEVICE).float(), dim=1)
    best = torch.full((len(s),), -float("inf"), device=DEVICE)
    index = torch.zeros(len(s), dtype=torch.long, device=DEVICE)
    offset = 0
    for chunk in [reference] if torch.is_tensor(reference) else reference:
        r = F.normalize(chunk.to(DEVICE).float(), dim=1)
        for i in range(0, len(s), batch):
            sim, j = (s[i:i + batch] @ r.T).max(1)
            better = sim > best[i:i + batch]
            best[i:i + batch] = torch.where(better, sim, best[i:i + batch])
            index[i:i + batch] = torch.where(better, j + offset, index[i:i + batch])
        offset += len(chunk)
    return best.cpu(), index.cpu()


def nn_similarity(samples: torch.Tensor, reference, features: str, batch: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    """Per sample, the largest cosine similarity to `reference` on `features` and the index of that
    neighbour. `reference` is a tensor or an iterable of tensors (chunks, indexed in order)."""
    embed = NN_FEATURES[features]
    chunks = [reference] if torch.is_tensor(reference) else reference
    return nearest(embed(samples), (embed(c) for c in chunks), batch)


def cached_features(chunks, features: str, path: Path, rows: int) -> np.ndarray:
    """`features` of the `rows` rows that `chunks(start)` yields from chunk `start` on, computed once and
    kept at `path` (.npy, float32). Each chunk's features are saved as a complete part (written under a
    .tmp name, then renamed) as it is done, so an interrupted run resumes after its last complete part;
    a crash's partial .tmp part is discarded. The parts are joined into `path` at the end."""
    if not path.exists():
        parts = path.with_suffix(".parts")
        parts.mkdir(parents=True, exist_ok=True)
        for stale in parts.glob("*.tmp.npy"):
            stale.unlink()
        complete = lambda: sorted(parts.glob("[0-9][0-9][0-9][0-9][0-9][0-9].npy"))
        done = len(complete())
        assert [f.name for f in complete()] == [f"{i:06d}.npy" for i in range(done)], f"gaps in {parts}"
        for i, chunk in enumerate(chunks(done), done):
            np.save(parts / f"{i:06d}.tmp.npy", NN_FEATURES[features](chunk).cpu().numpy())
            (parts / f"{i:06d}.tmp.npy").rename(parts / f"{i:06d}.npy")
        files = complete()
        joined = np.concatenate([np.load(f) for f in files])
        assert len(joined) == rows, f"{len(joined)} feature rows for {rows} reference rows"
        np.save(path.with_suffix(".tmp.npy"), joined)
        path.with_suffix(".tmp.npy").rename(path)
        for f in files:
            f.unlink()
        parts.rmdir()
    return np.load(path, mmap_mode="r")


def histogram(similarities: dict, threshold: float, features: str, path: Path):
    """One histogram of several named similarity arrays, overlaid on shared bins, threshold marked."""
    lo = min(threshold, *(float(np.min(s)) for s in similarities.values())) - 1e-3
    bins = np.linspace(lo, 1 + 1e-3, 101)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for name, s in similarities.items():
        ax.hist(np.asarray(s), bins=bins, histtype="step", density=True, label=name)
    ax.axvline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel=f"max cosine similarity to reference ({features})", ylabel="density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def load_array(path) -> torch.Tensor:
    """An image or vector file: npz (`arr_0`, else its only array) or pt (a tensor, or a dict with
    `x`). uint8 NHWC images (last axis 1 or 3) are returned as NCHW."""
    if str(path).endswith(".pt"):
        obj = torch.load(path, map_location="cpu")
        x = obj["x"] if isinstance(obj, dict) else obj
    else:
        z = np.load(path)
        x = torch.from_numpy(z["arr_0"] if "arr_0" in z.files else z[z.files[0]])
    if x.dtype == torch.uint8 and x.ndim == 4 and x.shape[-1] in (1, 3) and x.shape[1] not in (1, 3):
        x = x.permute(0, 3, 1, 2)
    return x
