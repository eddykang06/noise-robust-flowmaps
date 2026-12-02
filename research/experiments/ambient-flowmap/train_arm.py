"""One arm of the unknown-sigma experiments: scripts.train with in-plane precision and recall
(brief, eddy 110e79f) added to every evaluation and, with --labels, each noisy training point's
sigma replaced by the estimator's sigma_hat (sigma_est.py; clean points keep 0). The labels file is
recorded in data.sigma_hat, so the plug-in run gets its own run id.

    python research/experiments/ambient-flowmap/train_arm.py [--labels <labels.pt>] --config <yaml> [overrides]

Precision: fraction of samples within R of the nearest clean reference point; recall: fraction
of reference points with a sample within R; both in the spiral's plane, per sampler step count.
"""

import argparse
from dataclasses import replace

import torch

import src.training as training
from src.config import load
from src.embed import frame

R = 0.05
score = training.score


def score_with_pr(cfg, generated, ref):
    out = score(cfg, generated, ref)
    plane = frame(ref.x)[:, :2]
    for steps, x in generated.items():
        d = torch.cdist(frame(x)[:, :2], plane)
        out[f"precision@{steps}"] = (d.min(1).values < R).float().mean().item()
        out[f"recall@{steps}"] = (d.min(0).values < R).float().mean().item()
    return out


training.score = score_with_pr

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels")
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    cfg = load(args.config, args.overrides)
    if args.labels:
        sigma_hat = torch.load(args.labels)["sigma_hat"]
        build = training.build_dataset

        def build_with_sigma_hat(c):
            data = build(c)
            assert len(data) == len(sigma_hat) and torch.equal(data.sigma > 0, sigma_hat > 0)
            return replace(data, sigma=sigma_hat.to(data.sigma))

        training.build_dataset = build_with_sigma_hat
        cfg = replace(cfg, data={**cfg.data, "sigma_hat": args.labels})
    training.train(cfg)
