"""True vs generated figure for one or more finished spiral runs, one row each
(see src/nrfm/plots.py); every run also writes its own at the end of training.

    python -m scripts.eval.plot <run_dir> [<run_dir> ...] --out <figure.png>
"""

import argparse
from pathlib import Path

from nrfm.datasets.spiral import figure_run
from nrfm.plots import save
from nrfm.training import build_dataset, load_run, reference, samples

parser = argparse.ArgumentParser()
parser.add_argument("run_dirs", type=Path, nargs="+")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

runs = []
for run_dir in args.run_dirs:
    cfg, net, _ = load_run(run_dir)
    ref = reference(cfg).to("cuda")
    runs.append(figure_run(cfg, build_dataset(cfg), ref, samples(net, cfg, ref)))
save(runs, args.out)
