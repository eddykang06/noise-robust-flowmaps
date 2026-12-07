"""Can the Hagen pilot's model overfit k tiles? (lead, 2026-12-07, after the patch-independent samples.) configs/hagen.yaml
as the pilot (x-prediction imfDiT-B/2 at patch 32), trained by nrfm.training.train on k seeded clean training tiles
only (the data module's build, subset), dihedral off so the k images are exactly the training set. Then 16 samples
at 1 and 8 steps from fixed noise, with the EMA and the online weights: per sample, the pixel MSE to the nearest of the k tiles, against each tile's MSE
to its own flat mean (a model that got only the intensity right); and a figure of the tiles and the samples.
A model that cannot reproduce one tile is broken; one that can, but whose pilot samples were patch noise, was
under-trained or under-sized.
    python hagen_overfit.py <name> <k> <steps> <batch> <out_root> [override ...]"""
import json
import sys
from pathlib import Path

import torch

from nrfm.config import load
from nrfm.datasets import hagen
from nrfm.models import build
from nrfm.plots import image_grid
from nrfm.training import draw, train


def main(name: str, k: int, steps: int, batch: int, out_root: Path, extra: list[str]):
    cfg = load("configs/hagen.yaml", [f"slug=hagen-overfit-{name}", "data.clean_frac=0.1", "data.keep_noisy=false",
                                      "train.dihedral=false", f"train.steps={steps}", f"train.eval_every={steps}",
                                      f"train.batch_size={batch}", f"train.log_every={min(250, steps)}",
                                      "metric.n_samples=64", "sampler.steps=[1, 8]", f"out_root={out_root}",
                                      f"runs_dir={out_root}/runs", *extra])
    full = hagen.build
    hagen.build = lambda c, gen: (lambda t: t[torch.randperm(len(t), generator=torch.Generator().manual_seed(5))[:k]])(full(c, gen))
    if not list((out_root / cfg.slug).glob("*/ckpt.pt")):   # a finished run is only evaluated again
        train(cfg)
    run = next((out_root / cfg.slug).glob("*/ckpt.pt")).parent
    state = torch.load(run / "ckpt.pt", map_location="cpu")
    tiles = hagen.build(cfg, torch.Generator().manual_seed(cfg.seed)).crop().x.cuda()
    eps = torch.randn((16, *tiles.shape[1:]), generator=torch.Generator().manual_seed(0)).cuda()
    report = {"name": name, "k": k, "steps": steps, "batch": batch, "extra": extra, "run": str(run),
              "flat_image_mse": round(tiles.flatten(1).var(1, correction=0).mean().item(), 5)}   # MSE to its flat mean
    rows = {}
    for key in ("ema", "net"):   # EMA decay 0.9999 keeps 0.9999^steps of the init: online weights too
        net = build(cfg.model)
        net.load_state_dict(state[key])
        net = net.cuda().eval()
        gates = torch.stack([b.attn_scale for b in [*net.net.shared_blocks, *net.net.u_heads]])
        report[key] = {"attn_scale_rms": round(gates.pow(2).mean().sqrt().item(), 5)}   # 0 at init: attention off
        for s in (1, 8):
            with torch.no_grad():
                g = draw(net, cfg, eps, s, None, 1.0).float()
            mse = ((g[:, None] - tiles[None]) ** 2).flatten(2).mean(2).min(1).values
            report[key][f"nearest_mse@{s}"] = {"median": round(mse.median().item(), 5), "max": round(mse.max().item(), 5)}
            rows[f"{key}, {s} step{'s' * (s > 1)}"] = hagen.to_images(g[:8].cpu())
    image_grid(hagen.to_images(tiles[torch.arange(8) % k].cpu()), rows, out_root / f"overfit-{name}.png",
               top=f"{name}: {k} training tile(s)")
    print(json.dumps(report), flush=True)
    (out_root / f"overfit-{name}.json").write_text(json.dumps(report, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]), sys.argv[6:])
