"""Final evaluation of a run's EMA network, configured by its `final_eval` section.

For every sampler step count in `steps` and guidance scale in `omega` (guidance on the interval
`interval` = [t_min, t_max]), draws `n_samples` samples
from the same seeded noise (labels arange(n) % classes if `class_balanced`, else the null class),
scores them with `metrics` (src/nrfm/metrics.py: FINAL) against the dataset's `final_reference(cfg)`
and appends one record (kind final_eval) to the runs file. A record names the checkpoint step,
the setting, the reference's provenance and the evaluator settings; a setting already recorded
with all of these is skipped, so a rerun or resumed evaluation appends nothing twice. Each setting's
samples are saved under <run_dir>/final_eval/ before scoring and reused, so a failure in scoring
does not repeat the sampling; per-sample arrays a metric returns (tensors) are saved beside them
and named in the record (`arrays`).

`nn_similarity` compares the samples on `nn_features` with the training set (`nn_references`). `seeds` (default: the
run's seed) repeats every setting with each sampling seed's noise; `sigma_predictor` (a labels file from
scripts/estimate_sigma.py) adds the noise level its estimator reads in the samples (`residual_sigma_*`).

    python -m scripts.eval.final_eval <run_dir> [key=value ...]   # overrides of the run's config
    python -m scripts.eval.final_eval <config.yaml> [key=value ...]   # the run that config (and overrides) trains
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from nrfm.config import REPO, Config, load, override
from nrfm.data import DEVICE
from nrfm.datasets import DATASETS
from nrfm.metrics import FINAL, IS_SPLIT, PR_K, fd_reference, final_features
from nrfm.sigma_estimator import load_predictor, residual_sigma
from nrfm.similarity import NN_FEATURES
from nrfm.training import build_dataset, draw, git_state, load_run


def labels(cfg: Config, n: int):
    """The same number of samples per class, or None (the null class)."""
    if not cfg.final_eval["class_balanced"]:
        return None
    classes = cfg.model["num_classes"]
    assert n % classes == 0, f"class-balanced: n_samples must be a multiple of the {classes} classes"
    return torch.arange(n, device=DEVICE) % classes


CHUNK = 256   # training rows per feature pass (a lazy set's rows are cropped chunk by chunk)


def symmetry(x: torch.Tensor, k: int) -> torch.Tensor:
    """The k-th of the 8 symmetries of the square on images [B, C, H, W] (k < 4: rotations; k >= 4: after a flip)."""
    return torch.rot90(x.flip(-1) if k >= 4 else x, k % 4, (-2, -1))


def nn_references(cfg: Config, features: str) -> dict:
    """Reference features for nearest-neighbour similarity, from the training set as build_dataset
    makes it (every row: `sigma_hat`, `keep_noisy` and `as_clean` ignored): `clean`, the clean samples, and with a
    synthetic corruption (`corruption.ops`), `noisy_signals`, the noisy samples' signals before it.
    Features come from the dataset's `nn_features(cfg, observed, features)` if it has one (ImageNet:
    cached features of the raw images), else from its images (`to_images`) or points, CHUNK rows at a time; a lazy
    training set (rows with `crop()`, e.g. Hagen tiles) is cropped per chunk. With `final_eval.nn_symmetries`, every
    image in each of the 8 symmetries of the square (rows symmetry-major: k * len + i). Only the rows each reference
    keeps are encoded."""
    full = replace(cfg, data={**{k: v for k, v in cfg.data.items() if k not in ("sigma_hat", "as_clean")}, "keep_noisy": True})
    clean = build_dataset(full).sigma == 0
    dataset = DATASETS[cfg.data["name"]]
    observed = dataset.build(full, torch.Generator().manual_seed(cfg.seed))
    copies = 8 if cfg.final_eval.get("nn_symmetries") else 1
    if hasattr(dataset, "nn_features"):
        if copies > 1:
            raise ValueError(f"final_eval.nn_symmetries: {cfg.data['name']} gives cached features, not images")
        feats = dataset.nn_features(full, observed, features)
    else:
        def view(rows):
            part = observed[rows]
            x = part.crop().x if hasattr(part, "crop") else part.x
            return dataset.to_images(x) if hasattr(dataset, "to_images") else x
        def encode(rows):   # rows symmetry-major: k * len(rows) + i
            return torch.cat([NN_FEATURES[features](symmetry(view(r), k) if k else view(r)).cpu()
                              for k in range(copies) for r in rows.split(CHUNK)])
        refs = {"clean": encode(torch.nonzero(clean).squeeze(1))}   # only the rows kept, encoded
        if cfg.corruption["ops"]:
            refs["noisy_signals"] = encode(torch.nonzero(~clean).squeeze(1))
        return refs
    refs = {"clean": feats[clean]}
    if cfg.corruption["ops"]:
        refs["noisy_signals"] = feats[~clean]
    return refs


def final_eval(run_dir: Path, overrides: list[str] = ()):
    trained, net, step = load_run(run_dir)
    cfg = Config(**override(asdict(trained), overrides))
    if cfg.final_eval is None:
        raise ValueError(f"{run_dir} has no final_eval section; copy one from configs/ or pass final_eval={{...}}")
    if not hasattr(DATASETS[cfg.data["name"]], "final_reference"):
        raise ValueError(f"{cfg.data['name']} final evaluation not specified yet: its dataset module has no final_reference")
    t_min, t_max = cfg.final_eval["interval"]
    cfg = replace(cfg, sampler={**cfg.sampler, "t_min": t_min, "t_max": t_max})
    fe, n = cfg.final_eval, cfg.final_eval["n_samples"]
    ref = DATASETS[cfg.data["name"]].final_reference(cfg)
    fd = [m.removeprefix("fd_") for m in fe["metrics"] if m.startswith("fd_")]
    if fd:   # Frechet distances on other features: the reference images' statistics, once
        ref["fd"] = fd_reference(ref["view"], fd)
    if "nn_similarity" in fe["metrics"]:
        ref["nn"] = {"features": fe["nn_features"], "threshold": fe["nn_threshold"],
                     "references": nn_references(cfg, fe["nn_features"])}
    predictor = load_predictor(fe["sigma_predictor"], DEVICE) if fe.get("sigma_predictor") else None
    y = labels(cfg, n)
    sampler = {k: v for k, v in cfg.sampler.items() if k not in ("steps", "omega", "batch")}
    evaluator = {"metrics": fe["metrics"], "features": cfg.metric.get("features"), "is_split": IS_SPLIT, "pr_k": PR_K,
                 "nn_features": fe.get("nn_features"), "nn_threshold": fe.get("nn_threshold"),
                 "sigma_predictor": fe.get("sigma_predictor")}
    runs_file = REPO / cfg.runs_dir / f"{cfg.slug}.jsonl"
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(line) for line in runs_file.read_text().splitlines()] if runs_file.exists() else []
    for seed, steps, omega in [(s, k, w) for s in fe.get("seeds", [cfg.seed]) for k in fe["steps"] for w in fe["omega"]]:
        eps = torch.randn((n, *ref["shape"]), generator=torch.Generator().manual_seed(seed)).to(DEVICE)
        key = {"kind": "final_eval", "run_id": trained.run_id, "checkpoint_step": step,
               "setting": {"steps": steps, "omega": omega, "sampler": sampler, "n_samples": n,
                           "class_balanced": fe["class_balanced"], "seed": seed},
               "reference": ref["source"], "evaluator": evaluator}
        if any(all(r.get(k) == v for k, v in key.items()) for r in done):
            print(f"seed {seed} steps {steps} omega {omega}: already recorded, skipped", flush=True)
            continue
        start = time.time()
        saved = run_dir / "final_eval" / (hashlib.sha1(json.dumps(key["setting"], sort_keys=True).encode()).hexdigest()[:12] + ".pt")
        if saved.exists():
            x = torch.load(saved)
        else:
            x = draw(net, cfg, eps, steps, y, omega).cpu()
            saved.parent.mkdir(exist_ok=True)
            torch.save(x, saved)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        view, feats, probs = final_features(cfg, x)
        metrics = {}
        for name in fe["metrics"]:
            metrics |= FINAL[name](view, feats, probs, y, ref, x)
        if predictor is not None:   # the noise level the sigma estimator reads in the samples
            sigma_hat = residual_sigma(predictor, x)
            metrics |= {"residual_sigma_median": float(sigma_hat.median()), "residual_sigma_mean": float(sigma_hat.mean()),
                        "residual_sigma": sigma_hat}
        arrays = {k: metrics.pop(k).numpy() for k in [k for k, v in metrics.items() if torch.is_tensor(v)]}
        record = {**key, "slug": cfg.slug, **git_state(), "wall_clock_s": round(time.time() - start, 1),
                  "metrics": metrics, "config": asdict(cfg)}
        if arrays:
            np.savez(saved.with_name(saved.stem + "-arrays.npz"), **arrays)
            record["arrays"] = str(saved.with_name(saved.stem + "-arrays.npz"))
        with open(runs_file, "a") as f:
            f.write(json.dumps(record) + "\n")
        done.append(record)
        print(f"seed {seed} steps {steps} omega {omega} " + " ".join(f"{k} {v:.5f}" for k, v in metrics.items()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    if args.run_dir.suffix in (".yaml", ".yml"):  # a config (with the overrides it was trained with): its run directory
        cfg = load(str(args.run_dir), args.overrides)
        args.run_dir = REPO / cfg.out_root / cfg.slug / cfg.run_id
    final_eval(args.run_dir, args.overrides)
