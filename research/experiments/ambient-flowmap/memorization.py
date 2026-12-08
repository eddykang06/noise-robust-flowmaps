"""Memorization check of a run's snapshot (lead, 2026-12-08; the protocol of the Hagen viability pilot's criterion):
DINOv2 nearest-neighbour similarity of N generated tiles (EMA and online weights, the configured sampler steps) to the
run's clean training tiles in all 8 symmetries (final_eval's nn_references on lazy tiles, final_eval.nn_symmetries),
against the same for N test tiles (the baseline): median, IQR, share above 0.95. Writes <out>/memorization.json and a
grid of the most similar samples above their nearest training tiles.
    python memorization.py <config> <ckpt.pt> <out> [override ...]"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from nrfm.config import load
from nrfm.datasets import DATASETS
from nrfm.models import build
from nrfm.plots import image_grid
from nrfm.similarity import NN_FEATURES, nearest
from nrfm.training import build_dataset, samples
from scripts.eval.final_eval import nn_references, symmetry

N = 2000


def stats(s: torch.Tensor) -> dict:
    q25, q50, q75 = np.quantile(s.double().numpy(), [0.25, 0.5, 0.75])
    return {"median": round(float(q50), 4), "iqr": [round(float(q25), 4), round(float(q75), 4)],
            "pct_above_0.95": round(100 * float((s > 0.95).float().mean()), 3)}


def main(config: str, ckpt: Path, out: Path, overrides: list[str]):
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(config, overrides)
    cfg = replace(cfg, final_eval={**cfg.final_eval, "nn_symmetries": True})
    dataset = DATASETS[cfg.data["name"]]
    refs = nn_references(cfg, "dinov2")["clean"]
    embed = lambda images: torch.cat([NN_FEATURES["dinov2"](c).cpu() for c in images.split(256)])
    test = dataset.reference(cfg, N, torch.Generator().manual_seed(1))   # N seeded kept test tiles
    base, _ = nearest(embed(dataset.to_images(test.x)), refs.split(65536))
    report = {"ckpt": str(ckpt), "references": len(refs), "test_baseline": stats(base), "samples": {}}
    state = torch.load(ckpt, map_location="cpu")
    report["step"] = int(state["step"])
    train = build_dataset(cfg)
    clean = torch.nonzero(train.sigma == 0).squeeze(1)
    for key in ("ema", "net"):
        net = build(cfg.model)
        net.load_state_dict(state[key])
        net = net.cuda().eval()
        with torch.no_grad():
            generated = samples(net, cfg, replace(test, x=test.x[:N]).to("cuda"))
        for steps, g in generated.items():
            images = dataset.to_images(g.cpu())
            sim, index = nearest(embed(images), refs.split(65536))
            report["samples"][f"{key}@{steps}"] = stats(sim)
            if key == "ema" and steps == max(generated):
                top = sim.argsort(descending=True)[:12]
                near = torch.stack([symmetry(dataset.to_images(train[clean[[int(index[i]) % len(clean)]]].crop().x),
                                             int(index[i]) // len(clean))[0] for i in top])
                image_grid(images[top], {"nearest training tile": near}, out / f"nearest-{key}-{steps}step.png",
                           top="generated (most similar)")
    print(json.dumps(report, indent=1), flush=True)
    (out / "memorization.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
