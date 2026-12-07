"""T3 (brief, 2026-12-07): can the model overfit k training samples? Any config, trained by nrfm.training.train on k
seeded training samples (the dataset module's build, subset), then sampled from the online weights (the EMA at 0.9999
still holds most of the init after a few thousand steps) from fixed noise: with the configured sampler at 1 and 8
steps, or (`--euler`, for plain flow matching, objective.data_proportion=1: r = t, so the JVP term is zero) a 50-step
Euler ODE on the velocity at h = 0. Per sample: pixel MSE to the nearest of the k samples, against each one's MSE to its
own flat mean. Figure: the k samples above the generated ones.
    python overfit.py <config> <name> <k> <steps> <batch> <out_root> [--euler] [override ...]"""
import json
import sys
from pathlib import Path

import torch

from nrfm.config import load
from nrfm.datasets import DATASETS
from nrfm.models import build
from nrfm.plots import image_grid
from nrfm.training import draw, train


def images(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> uint8 [B, 3, H, W], first channel."""
    return ((x[:, :1].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).expand(-1, 3, -1, -1)


@torch.no_grad()
def euler(net, eps: torch.Tensor, steps: int, y: torch.Tensor) -> torch.Tensor:
    z, n = eps, len(eps)
    ones, zeros = torch.ones(n, device=eps.device), torch.zeros(n, device=eps.device)
    for i in range(steps, 0, -1):
        t = torch.full((n,), i / steps, device=eps.device)
        z = z - net(z, t, zeros, ones, zeros, ones, y)[0] / steps   # velocity at h = 0
    return z


def main(config: str, name: str, k: int, steps: int, batch: int, out_root: Path, ode: bool, extra: list[str]):
    cfg = load(config, [f"slug=overfit-{name}", f"train.steps={steps}", f"train.eval_every={steps}",
                        f"train.batch_size={batch}", f"train.log_every={min(250, steps)}", "metric.n_samples=64",
                        "sampler.steps=[1, 8]", f"out_root={out_root}", f"runs_dir={out_root}/runs", *extra])
    module = DATASETS[cfg.data["name"]]
    full = module.build
    module.build = lambda c, gen: (lambda d: d[torch.randperm(len(d), generator=torch.Generator().manual_seed(5))[:k]])(full(c, gen))
    if not list((out_root / cfg.slug).glob("*/ckpt.pt")):
        train(cfg)
    run = next((out_root / cfg.slug).glob("*/ckpt.pt")).parent
    net = build(cfg.model)
    net.load_state_dict(torch.load(run / "ckpt.pt", map_location="cpu")["net"])
    net = net.cuda().eval()
    data = module.build(cfg, torch.Generator().manual_seed(cfg.seed))
    x = (data.crop() if hasattr(data, "crop") else data).x.cuda()
    eps = torch.randn((16, *x.shape[1:]), generator=torch.Generator().manual_seed(0)).cuda()
    y = torch.full((16,), cfg.model["num_classes"], device="cuda")   # the null class
    report = {"name": name, "config": config, "k": k, "steps": steps, "batch": batch, "extra": extra, "run": str(run),
              "flat_mse": round(x.flatten(1).var(1, correction=0).mean().item(), 5)}
    rows = {}
    for s in ((50,) if ode else (1, 8)):
        g = (euler(net, eps, s, y) if ode else draw(net, cfg, eps, s, None, 1.0)).float()
        mse = ((g[:, None] - x[None]) ** 2).flatten(2).mean(2).min(1).values
        report[f"nearest_mse@{s}"] = {"median": round(mse.median().item(), 5), "max": round(mse.max().item(), 5)}
        rows[f"{'Euler ' if ode else ''}{s} step{'s' * (s > 1)}"] = images(g[:8].cpu())
    image_grid(images(x[torch.arange(8) % k].cpu()), rows, out_root / f"overfit-{name}.png", top=f"{name}: {k} training samples")
    print(json.dumps(report), flush=True)
    (out_root / f"overfit-{name}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    ode = "--euler" in args
    args = [a for a in args if a != "--euler"]
    main(args[0], args[1], int(args[2]), int(args[3]), int(args[4]), Path(args[5]), ode, args[6:])
