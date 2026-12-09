"""CIFAR-10 with its 10 class labels, scaled to [-1, 1]: `[N, 3, 32, 32]`. Training uses the train
split in file order (position i of the training set is image i of the train split, which split and
levels files index), or the first `data.n` of a seeded permutation; the reference for metrics during
training is the seeded test split, and `final_eval.reference` names the splits whose Inception
statistics FID is computed against (the first primary). No flips or other augmentation (iMF has none).

The training set is not held on the GPU (`ON_DEVICE = False`), so its corruption is computed once and
stored under <root>/cifar10/observed/<fingerprint>/ with a manifest (src/nrfm/training.py: build_dataset).
"""

import pickle
import tarfile
import urllib.request
from functools import cache

import numpy as np
import torch

from nrfm.config import Config
from nrfm.data import Batch
from nrfm.datasets import root, sha256
from nrfm.plots import image_grid

PIXELS = True
ON_DEVICE = False
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"  # the archive's published checksum
BATCHES = {"train": [f"data_batch_{i}" for i in range(1, 6)], "test": ["test_batch"]}


def download():
    """The Python archive -> <root>/cifar10/{train,test}.npz with uint8 `images` [N, 32, 32, 3] and `labels`."""
    import hashlib
    out = root() / "cifar10"
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "cifar-10-python.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{archive} does not match the published MD5 {MD5}")
    with tarfile.open(archive) as tar:
        for split, names in BATCHES.items():
            parts = [pickle.load(tar.extractfile(f"cifar-10-batches-py/{n}"), encoding="bytes") for n in names]
            images = np.concatenate([p[b"data"] for p in parts]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            labels = np.concatenate([p[b"labels"] for p in parts]).astype(np.int64)
            np.savez(out / f"{split}.npz", images=images, labels=labels)
    archive.unlink()


@cache
def load(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    files = np.load(root() / "cifar10" / f"{split}.npz")
    x = torch.from_numpy(files["images"]).permute(0, 3, 1, 2).float() / 127.5 - 1
    return x.contiguous(), torch.from_numpy(files["labels"]).long()


def build(cfg: Config, gen: torch.Generator) -> Batch:
    x, y = load("train")
    if cfg.data["n"] is not None:
        idx = torch.randperm(len(y), generator=gen)[:cfg.data["n"]]
        x, y = x[idx], y[idx]
    return Batch(x=x, sigma=torch.zeros(len(y)), cond=y)


def reference(cfg: Config, n: int, gen: torch.Generator) -> Batch:
    x, y = load("test")
    idx = torch.randperm(len(y), generator=gen)[:n]
    return Batch(x=x[idx], sigma=torch.zeros(len(idx)), cond=y[idx])


def to_images(x: torch.Tensor) -> torch.Tensor:
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def real(split: str):
    yield to_images(load(split)[0])


def features(split: str):
    """Inception features and class probabilities of a whole split, computed once and stored under
    <root>/cifar10/ keyed by the Inception network's checksum."""
    from nrfm.metrics import inception_features
    net = sha256(root() / "weights" / "inception-2015-12-05.pt")[:12]
    path = root() / "cifar10" / f"inception-{split}-{net}.pt"
    if not path.exists():
        feats, probs = inception_features(to_images(load(split)[0]))
        torch.save({"features": feats.cpu(), "probs": probs.cpu()}, path)
    return torch.load(path)["features"]


def final_reference(cfg: Config) -> dict:
    """`final_eval.reference`: a list of splits; FID against each split's Inception statistics (`fid` for
    the first, `fid_<split>` for the rest), precision/recall against the first split's features."""
    from nrfm.metrics import mean_cov
    splits = cfg.final_eval["reference"]
    feats = {s: features(s) for s in splits}
    return {"stats": {s: mean_cov(f) for s, f in feats.items()}, "features": feats[splits[0]], "shape": (3, 32, 32),
            "source": {s: {"file": f"cifar10/{s}.npz", "sha256": sha256(root() / "cifar10" / f"{s}.npz")} for s in splits}}


def figure(cfg: Config, data: Batch, ref: Batch, generated: dict, path):
    image_grid(to_images(ref.x[:8]), {k: to_images(x[:8]) for k, x in generated.items()}, path)
