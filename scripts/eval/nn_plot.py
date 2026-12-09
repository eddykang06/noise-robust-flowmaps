"""Overlay the per-sample nearest-neighbour similarities of several final_eval records (arms) in one
histogram (src/nrfm/similarity.py: histogram).

    python -m scripts.eval.nn_plot <out.png> <label>=<arrays.npz> [...] [--reference clean] [--threshold 0.95]
        [--features dinov2]

`<arrays.npz>` is a final_eval record's `arrays` file; `--reference` picks `nn_<reference>_similarity`.
"""

import argparse
from pathlib import Path

import numpy as np

from nrfm.similarity import histogram

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("arms", nargs="+", help="label=arrays.npz")
parser.add_argument("--reference", default="clean")
parser.add_argument("--threshold", type=float, default=0.95)
parser.add_argument("--features", default="dinov2")
args = parser.parse_args()
arms = dict(arm.split("=", 1) for arm in args.arms)
histogram({label: np.load(path)[f"nn_{args.reference}_similarity"] for label, path in arms.items()},
          args.threshold, args.features, args.out)
