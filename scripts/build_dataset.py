"""Build (and, for datasets off the GPU, store) a config's training set ahead of training, and check it.

    python -m scripts.build_dataset --config <cfg.yaml> [key=value ...]

Training builds the same set itself (src/nrfm/training.py: build_dataset); building first stores it with
its manifest under <data root>/<dataset>/observed/<fingerprint>/ and writes checks to
<data root>/<dataset>/checks/<slug>/: `checks.json` (counts per class, and the corruption measured
against the clean images: the added noise's std, its std in units of each sample's sigma, mean, excess
kurtosis, largest value; blur ops are re-applied to the clean images first, so the noise is what the
additive ops added) and `grid.png` (clean images over their observed versions, display copies clipped).
"""

import argparse
import json
from dataclasses import replace

import torch

from nrfm.config import load
from nrfm.corrupt import OPS
from nrfm.datasets import DATASETS, root
from nrfm.plots import image_grid
from nrfm.sigma_estimator import fingerprint
from nrfm.training import build_dataset


def moments(z: torch.Tensor) -> dict:
    z = z.double().flatten()
    m, s = z.mean(), z.std()
    return {"std": s.item(), "mean": m.item(), "excess_kurtosis": (((z - m) / s) ** 4).mean().item() - 3,
            "max_abs": z.abs().max().item()}


def checks(cfg, obs, clean) -> dict:
    corrupted = obs.sigma > 0
    if obs.nongaussian is not None:
        corrupted |= obs.nongaussian
    out = {"slug": cfg.slug, "fingerprint": fingerprint(cfg), "n": len(obs), "n_corrupted": int(corrupted.sum()),
           "clean_unchanged": bool(torch.equal(obs.x[~corrupted], clean.x[~corrupted])),
           "per_class": {int(c): {"clean": int(((clean.cond == c) & ~corrupted).sum()),
                                  "corrupted": int(((clean.cond == c) & corrupted).sum())}
                         for c in clean.cond.unique()}}
    ops = cfg.corruption["ops"]
    if not corrupted.any():
        return out
    names = [op["name"] for op in ops]
    base = clean[corrupted]
    if names[:names.count("blur")] == ["blur"] * names.count("blur"):  # blur ops first: re-apply them
        for op in ops:
            if op["name"] != "additive":
                base = OPS[op["name"]](base, torch.Generator().manual_seed(0), **{k: v for k, v in op.items() if k != "name"})
        out["blur_residual"] = moments(base.x - clean.x[corrupted])
    noise, sigma = obs.x[corrupted] - base.x, obs.sigma[corrupted]
    if "additive" in names:
        out["noise"] = moments(noise)
        positive = sigma > 0
        out["noise_per_sigma"] = moments(noise[positive] / sigma[positive].view(-1, 1, 1, 1))
        out["sigma"] = {"mean": sigma.mean().item(), "min": sigma.min().item(), "max": sigma.max().item()}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    cfg = load(args.config, args.overrides)
    dataset = DATASETS[cfg.data["name"]]
    as_built = {**cfg.data, "keep_noisy": True, "as_clean": False, "phantom_noisy": False}  # the stored set as built
    obs = build_dataset(replace(cfg, data=as_built))
    clean = dataset.build(cfg, torch.Generator().manual_seed(cfg.seed))
    report = checks(cfg, obs, clean)
    if not cfg.data["keep_noisy"]:
        report["kept_for_training"] = len(build_dataset(cfg))
    if cfg.data.get("phantom_noisy"):  # the control's levels, without the noise; training reaches its clean rows only
        labels = build_dataset(cfg)
        report["phantom_noisy"] = {"same_levels_as_stored": bool(torch.equal(labels.sigma, obs.sigma)),
                                   "clean_images_trained": int((labels.sigma == 0).sum()),
                                   "slots_labelled_noisy": int((labels.sigma > 0).sum())}
    out = root() / cfg.data["name"] / "checks" / cfg.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "checks.json").write_text(json.dumps(report, indent=1))
    corrupted = torch.nonzero((obs.sigma > 0) | (obs.nongaussian if obs.nongaussian is not None else False)).squeeze(1)
    show = corrupted[:10] if len(corrupted) else torch.arange(10)
    image_grid(dataset.to_images(clean.x[show]), {"observed": dataset.to_images(obs.x[show])}, out / "grid.png", top="clean")
    print(json.dumps(report))
