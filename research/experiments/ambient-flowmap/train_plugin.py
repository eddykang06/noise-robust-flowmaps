"""Plug-in arm of the unknown-sigma quick pass: scripts.train, except each noisy training
point's sigma is replaced by the estimator's sigma_hat (sigma_est.py); clean points keep 0.
The labels file is recorded in data.sigma_hat, so the run gets its own run id.

    python research/experiments/ambient-flowmap/train_plugin.py <labels.pt> --config <yaml> [overrides]
"""

import argparse
from dataclasses import replace

import torch

import src.training as training
from src.config import load

parser = argparse.ArgumentParser()
parser.add_argument("labels")
parser.add_argument("--config", required=True)
parser.add_argument("overrides", nargs="*")
args = parser.parse_intermixed_args()

sigma_hat = torch.load(args.labels)["sigma_hat"]
build = training.build_dataset


def build_with_sigma_hat(cfg):
    data = build(cfg)
    assert len(data) == len(sigma_hat) and torch.equal(data.sigma > 0, sigma_hat > 0)
    return replace(data, sigma=sigma_hat.to(data.sigma))


training.build_dataset = build_with_sigma_hat
cfg = load(args.config, args.overrides)
training.train(replace(cfg, data={**cfg.data, "sigma_hat": args.labels}))
