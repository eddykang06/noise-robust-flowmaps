"""Corruption-pipeline PR: noise statistics of the noisy samples per dataset through build_dataset
(additive Gaussian, sigma^2 ~ U[0, 1], half clean): noisy share, sigma range and mean, z = (observed -
clean) / sigma (mean, std, excess kurtosis), clean samples untouched, flags; MNIST with a blur op;
reproducibility from the seed. Usage: python corrupt_stats.py <out.npz>  (PR tree, NRFM_DATA set);
writes the spiral's noisy x and sigma for the old-vs-new comparison."""
import sys

import numpy as np
import torch

from src.config import load
from src.training import build_dataset

GAUSS = "corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"
for config, extra in [("configs/ambient_imf.yaml", []), ("configs/mnist.yaml", ["data.n=20000"]),
                      ("configs/imagenet.yaml", ["data.n=20000"])]:
    clean = build_dataset(load(config, ["slug=stats", *extra]))
    cfg = load(config, ["slug=stats", *extra, GAUSS])
    obs = build_dataset(cfg)
    noisy = obs.sigma > 0
    z = ((obs.x - clean.x)[noisy].flatten(1) / obs.sigma[noisy, None]).double()
    kurt = ((z - z.mean()) ** 4).mean() / z.var() ** 2 - 3
    again = build_dataset(cfg)
    print(f"{config}: n {len(obs)}, noisy {noisy.float().mean():.4f}, sigma {obs.sigma[noisy].min():.4f}-{obs.sigma[noisy].max():.4f} "
          f"(mean sigma^2 {(obs.sigma[noisy] ** 2).mean():.4f}, expect 0.5), z mean {z.mean():.5f} std {z.std():.5f} "
          f"ex. kurtosis {kurt:.4f}; clean untouched {torch.equal(obs.x[~noisy], clean.x[~noisy])}; "
          f"flagged {int(obs.nongaussian.sum())}; reproducible {torch.equal(obs.x, again.x) and torch.equal(obs.sigma, again.sigma)}")
    if config.endswith("ambient_imf.yaml"):
        np.savez(sys.argv[1], x=obs.x.numpy(), sigma=obs.sigma.numpy(), clean=clean.x.numpy())
blur = build_dataset(load("configs/mnist.yaml", ["slug=stats", "data.n=2000",
                                                 "corruption={clean_frac: 0.5, ops: [{name: blur, sigma_px: [0.5, 2.0]}]}"]))
print(f"mnist blur: flagged {blur.nongaussian.float().mean():.4f}, sigma all 0 {bool((blur.sigma == 0).all())}")
