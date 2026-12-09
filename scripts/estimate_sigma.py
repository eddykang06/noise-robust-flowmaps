"""Estimate each noisy training point's sigma (src/nrfm/sigma_estimator.py) and save the labels.

    python -m scripts.estimate_sigma <labels.pt> --config configs/noise_robust_imf.yaml [key=value ...]

Fits the estimator on the clean points of the training set the config builds, labels the noisy
points, saves {sigma_hat[, s], fingerprint, predictor} for the whole training set to <labels.pt> (training
checks the fingerprint against its config's data, corruption and seed; `predictor` is the fitted estimator, which
final_eval's `sigma_predictor` applies to generated samples) and appends one record to the runs file. Train on the labels with the same config plus `data.sigma_hat=<labels.pt>`.
The true sigma of the noisy points is used only to score the labels.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from nrfm.config import REPO, load
from nrfm.datasets import DATASETS
from nrfm.sigma_estimator import checks, fingerprint, fit, label, predict
from nrfm.training import build_dataset, git_state

parser = argparse.ArgumentParser()
parser.add_argument("labels")
parser.add_argument("--config", required=True)
parser.add_argument("overrides", nargs="*", help="dotted key=value, e.g. sigma_estimator.max_steps=5000")
args = parser.parse_intermixed_args()
cfg = load(args.config, args.overrides)
est = cfg.sigma_estimator
if est is None:
    parser.error(f"{args.config} has no sigma_estimator section; copy the one in configs/noise_robust_imf.yaml")

torch.manual_seed(cfg.seed)
data = build_dataset(cfg)
data = data.to("cuda") if DATASETS[cfg.data["name"]].ON_DEVICE else data
noisy = data.sigma > 0
g, val, n_fit, n_hold = fit(data, torch.nonzero(~noisy).squeeze(1), cfg, "cuda")
mu, s = predict(g, data, torch.arange(len(data), device=data.x.device), est, "cuda")
noisy, sigma = noisy.to(mu.device), data.sigma.to(mu.device)
out = Path(args.labels)
out.parent.mkdir(parents=True, exist_ok=True)
predictor = {"state": g.state_dict(), "name": est["name"], "shape": tuple(data.x.shape[1:]), "uncertainty": est["uncertainty"]}
torch.save({**label(mu, s, noisy), "fingerprint": fingerprint(cfg), "predictor": predictor}, out)

content = {"seed": cfg.seed, "data": cfg.data, "corruption": cfg.corruption, "sigma_estimator": est}
digest = hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()[:8]
metrics = {"noisy": checks(mu[noisy], None if s is None else s[noisy], sigma[noisy]),
           "validation": val, "n_fit": n_fit, "n_hold": n_hold, "n_noisy": int(noisy.sum())}
record = {"run_id": f"sigma-est-s{cfg.seed}-{digest}", "slug": cfg.slug, **git_state(), "seed": cfg.seed,
          "step": val["stop_step"], "labels": str(out), "metrics": metrics, "config": content}
runs_file = REPO / cfg.runs_dir / f"{cfg.slug}.jsonl"
runs_file.parent.mkdir(parents=True, exist_ok=True)
with open(runs_file, "a") as f:
    f.write(json.dumps(record) + "\n")
print(json.dumps(record["metrics"]))
