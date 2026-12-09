"""Nearest-neighbour similarity of samples from any model to a reference set (src/nrfm/similarity.py).

    python -m scripts.eval.nn_similarity --samples a.npz [b.npz ...] --reference <file | dataset:split> \
        --features dinov2 --out <dir> [--threshold 0.95]

Samples and file references: npz or pt, uint8 images (NCHW or NHWC) or float vectors. A
`dataset:split` reference streams that split's real images through the dataset registry
(`real(split)`), read once for all samples files. Writes per samples file <out>/<stem>.npz
(`similarity`, `index`), all summaries (median, 90th and 99th percentiles, fraction above the
threshold) to <out>/summary.json, and one histogram of all files to <out>/histogram.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from nrfm.datasets import DATASETS
from nrfm.similarity import histogram, load_array, nn_similarity


def reference(spec: str):
    if Path(spec).exists():
        return load_array(spec)
    name, split = spec.split(":")
    return DATASETS[name].real(split)


def main(samples: list[Path], ref: str, features: str, out: Path, threshold: float):
    arrays = [load_array(p) for p in samples]
    sim, index = nn_similarity(torch.cat(arrays), reference(ref), features)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for path, s, i in zip(samples, sim.split([len(a) for a in arrays]), index.split([len(a) for a in arrays])):
        s = s.numpy()
        np.savez(out / f"{path.stem}.npz", similarity=s, index=i.numpy())
        summary[path.stem] = {"samples": str(path), "reference": ref, "features": features, "n": len(s),
                              "median": float(np.median(s)), "p90": float(np.percentile(s, 90)),
                              "p99": float(np.percentile(s, 99)), "threshold": threshold,
                              "frac_above": float((s > threshold).mean())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    histogram({name: np.load(out / f"{name}.npz")["similarity"] for name in summary}, threshold, features,
              out / "histogram.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.95)
    args = parser.parse_args()
    print(json.dumps(main(args.samples, args.reference, args.features, args.out, args.threshold), indent=1))
