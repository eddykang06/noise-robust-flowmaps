"""The toy: a two-armed spiral, scaled to unit variance per coordinate and observed in
`data.dim` dimensions on a fixed random plane (src/nrfm/embed.py). Noise is added in the
plane's frame, before the rotation, so per-coordinate noise keeps its shape in the plane.
Each point's arm is its class label (`model.num_classes: 2` for class-conditional runs)."""

import json
import math
from dataclasses import replace

import torch

from nrfm.config import REPO, Config
from nrfm.data import Batch
from nrfm.embed import frame, observe, pad
from nrfm.metrics import wasserstein2
from nrfm.plots import save

PIXELS = False  # points, not images
ON_DEVICE = True


def spiral(n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-armed spiral with small radial jitter, and each point's arm (0 or 1)."""
    t = 3 * math.pi * torch.rand(n, generator=gen).sqrt()
    arm = torch.randint(0, 2, (n,), generator=gen)
    r = t + 0.1 * torch.randn(n, generator=gen)
    xy = (2 * arm - 1)[:, None] * torch.stack([r * t.cos(), r * t.sin()], 1)
    return xy / 4.71, arm  # per-coordinate std: sqrt((E[t^2] + 0.01) / 2), E[t^2] = 9 pi^2 / 2


def sample_clean(n: int, gen: torch.Generator) -> Batch:
    """Clean points labelled by their arm (used only by class-conditional runs)."""
    x, arm = spiral(n, gen)
    return Batch(x=x, sigma=torch.zeros(n), cond=arm)


def build(cfg: Config, gen: torch.Generator) -> Batch:
    return observe(pad(sample_clean(cfg.data["n"], gen), cfg.data["dim"]))


def reference(cfg: Config, n: int, gen: torch.Generator) -> Batch:
    return observe(pad(sample_clean(n, gen), cfg.data["dim"]))


def final_reference(cfg: Config) -> dict:
    """`final_eval.n_samples` fresh samples from the seed `final_eval.reference`, the same for
    every run."""
    seed = cfg.final_eval["reference"]
    batch = reference(cfg, cfg.final_eval["n_samples"], torch.Generator().manual_seed(seed))
    return {"batch": batch, "shape": (cfg.data["dim"],), "source": {"seed": seed}}


def figure_run(cfg: Config, data: Batch, ref: Batch, generated: dict) -> dict:
    """What `nrfm.plots` draws for one run, in the plane: its records so far and the
    metric's floor, the score of a second, independent clean sample."""
    runs_file = REPO / cfg.runs_dir / f"{cfg.slug}.jsonl"
    records = [r for r in map(json.loads, runs_file.read_text().splitlines())
               if r["run_id"] == cfg.run_id]
    other = sample_clean(len(ref), torch.Generator().manual_seed(20_000 + cfg.seed))
    plane = lambda x: frame(x)[:, :2]
    floor = wasserstein2(other.x, plane(ref.x))
    return {"label": cfg.run_id, "data": replace(data, x=plane(data.x)), "true": plane(ref.x),
            "generated": {steps: plane(x) for steps, x in generated.items()},
            "records": records, "metric": cfg.metric["name"], "floor": floor}


def figure(cfg: Config, data: Batch, ref: Batch, generated: dict, path):
    save([figure_run(cfg, data, ref, generated)], path)
