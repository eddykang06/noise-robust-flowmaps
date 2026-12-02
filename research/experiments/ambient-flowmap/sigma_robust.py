"""Estimator robustness (brief, eddy 110e79f, step 1), seed 42: the sigma estimator of
sigma_est.py fitted and scored on sigma^2 ~ U[0, 1] corruption of the spiral (n = 100k, 50% clean)
for D in {2, 8, 64} (50k clean points); for 1k, 5k, 25k and 50k clean points (D = 64; the first k
clean points of the training set); and for uniform instead of Gaussian noise (D = 64, 50k
clean). Scored on the 50k noisy points against their true sigma: RMS error of log sigma_hat
overall and per sigma bin, and coverage of sigma < sigma_hat e^{2s}. One runs-file record each.

    python research/experiments/ambient-flowmap/sigma_robust.py
"""

import json

import torch

from src.config import load
from src.training import REPO, build_dataset, git_state

from sigma_est import BATCH, LR, SIG_MAX, SIG_MIN, STEPS, checks, fit

CONFIG = "research/experiments/ambient-flowmap/spiral-ambient.yaml"
SETTINGS = ([("gaussian_uniform_var", d, 50_000) for d in (2, 8, 64)]
            + [("gaussian_uniform_var", 64, k) for k in (1_000, 5_000, 25_000)]
            + [("box_uniform_var", 64, 50_000)])

for noise, dim, n_clean in SETTINGS:
    cfg = load(CONFIG, ["data.n=100000", f"data.dim={dim}", f"model.dim={dim}",
                        f"corruption={{name: {noise}, var_max: 1.0, clean_frac: 0.5}}"])
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg).to("cuda")
    noisy = data.sigma > 0
    g, held, n_fit, n_hold = fit(data.x[~noisy][:n_clean], cfg.seed)
    metrics = {"noisy_train": checks(g, data.x[noisy], data.sigma[noisy], bins=True),
               "held_out": held, "n_fit": n_fit, "n_hold": n_hold, "n_noisy": int(noisy.sum())}
    record = {"run_id": f"sigma-robust-{noise}-d{dim}-c{n_clean}-s{cfg.seed}", "slug": cfg.slug,
              **git_state(), "seed": cfg.seed, "step": STEPS, "metrics": metrics,
              "config": {"estimator": {"steps": STEPS, "batch": BATCH, "lr": LR,
                                       "sigma_range": [SIG_MIN, SIG_MAX], "n_clean": n_clean},
                         "data": cfg.data, "corruption": cfg.corruption}}
    with open(REPO / cfg.runs_dir / f"{cfg.slug}.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    print(record["run_id"], json.dumps(metrics), flush=True)
