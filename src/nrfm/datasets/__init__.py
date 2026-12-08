"""Datasets, selected by `data.name`. Each module provides

    build(cfg, gen) -> Batch                 the observed training set before corruption: clean
                                             data (sigma 0), or data with its own noise and sigma
    reference(cfg, n, gen) -> Batch          n fresh clean samples (with labels) for evaluation
    final_reference(cfg) -> dict             the real side of scripts/eval/final_eval.py, from
                                             `final_eval.reference`: `shape` (of one sample),
                                             `source` (provenance), and the batch (`batch`) or
                                             named FID statistics (`stats`) and features (`features`)
                                             its metrics need (src/nrfm/metrics.py: FINAL)
    figure(cfg, data, ref, generated, path)  a figure of true against generated samples
    ON_DEVICE                                whether the training set is moved to the GPU whole
    PIXELS                                   whether x are pixel-space images (pixel-only corruptions)

and image datasets `to_images(x) -> uint8 [B, 3, H, W]` for the image metrics, and
`real(split)`, the split's real images as uint8 [B, 3, H, W] chunks (scripts/eval/nn_similarity.py). Prepared files
live under `root()`: `$NRFM_DATA`, by default `data/` in the repository (scripts/prepare_data.py).
A new dataset is one module here plus one entry below.
"""

import hashlib
import os
from functools import cache
from pathlib import Path


def root() -> Path:
    return Path(os.environ.get("NRFM_DATA", Path(__file__).resolve().parents[3] / "data"))


@cache
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


from nrfm.datasets import cifar10, fmd, hagen, imagenet, mnist, spiral  # noqa: E402

DATASETS = {"spiral": spiral, "mnist": mnist, "imagenet": imagenet, "fmd": fmd, "cifar10": cifar10, "hagen": hagen}
