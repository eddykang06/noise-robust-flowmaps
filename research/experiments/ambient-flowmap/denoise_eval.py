"""Paired denoising of Hagen test tiles by the sweep's runs 2 and 3 (brief 2026-12-10). No training.
Pairs: N seeded kept clean test tiles (as final_reference builds them: the test fields' long exposures, each with its
own rescale, the run's calibration) and, at the same field and position, the short exposure (the "noisy" transform),
both 2 x 2-averaged. The noisy tile is y = x + sigma * noise with sigma = 2 / (hi - lo) / average.
Estimators, per run (100k EMA weights), with z = y / (1 + sigma) at t_s = sigma / (1 + sigma) (t = 0 data, 1 noise):
  jump k:   k uniform flow-map steps from t_s to 0, z <- z - (t - r) u(z, r, t), as nrfm.sampling.imf;
  posterior mean: x_hat = z - t_s u(z, t_s, t_s) (h = t - r = 0 gives the instantaneous velocity).
Baseline: y. Metrics against the long exposure: PSNR and SSIM per tile (data range 2: model values in [-1, 1];
SSIM as Wang et al. 2004, 11 x 11 Gaussian window, sigma 1.5, K = 0.01, 0.03); FID of each set (and of the N long
exposures, the floor) against all kept clean test tiles. Writes <out>/denoise.npz (per-tile arrays, tile indices,
FIDs, the EXAMPLES seeded tiles of every set) and prints a JSON table.
    python denoise_eval.py <out> <run2 ckpt> <run3 ckpt>"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nrfm.config import load
from nrfm.datasets import hagen
from nrfm.metrics import FEATURES, fid_scores
from nrfm.models import build

N, EXAMPLES, STEPS, BATCH = 1024, 6, (1, 2, 4), 64


def ssim(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    """Per-image SSIM of [B, 1, H, W] tensors (Wang et al. 2004; valid convolution, population moments)."""
    g = torch.exp(-(torch.arange(11, dtype=torch.float64, device=x.device) - 5) ** 2 / (2 * 1.5 ** 2))
    w = (g[:, None] * g[None, :] / g.sum() ** 2)[None, None].to(x.dtype)
    blur = lambda v: F.conv2d(v, w)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    s = (2 * mx * my + c1) * (2 * cxy + c2) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s.mean((1, 2, 3))


def psnr(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0) -> torch.Tensor:
    return 10 * torch.log10(data_range ** 2 / (x - y).pow(2).mean((1, 2, 3)))


def pairs(cfg):
    """(noisy, clean, sigma, indices): N seeded pairs of kept test tiles, [N, 1, H, W] each."""
    high, low, meta = hagen.load()
    test = hagen.tiles_of(meta["test"], "clean", cfg, 0.0)
    cal = hagen.calibration(cfg)
    fields = np.stack([hagen.transform(np.asarray(low[k]), k, "noisy", cal) for k in meta["test"]])
    noisy = replace(test, fields=torch.from_numpy(fields)[:, None])
    pick = torch.randperm(len(test), generator=torch.Generator().manual_seed(cfg.seed))[:N]
    sigma = 2 / (cal["hi"] - cal["lo"]) / cfg.data.get("average", 1)
    return noisy[pick].crop().x, test[pick].crop().x, sigma, pick


@torch.no_grad()
def jump(net, z, t: float, steps: int):
    ts = torch.linspace(t, 0.0, steps + 1).tolist()
    for a, b in zip(ts[:-1], ts[1:]):
        full = lambda v: torch.full((len(z),), v, device=z.device)
        z = z - (a - b) * net(z, full(a), full(a - b))[0]
    return z


@torch.no_grad()
def posterior_mean(net, z, t: float):
    return z - t * net(z, torch.full((len(z),), t, device=z.device), torch.zeros(len(z), device=z.device))[0]


def main(out: Path, ckpts: dict):
    out.mkdir(parents=True, exist_ok=True)
    cfg = load("configs/hagen.yaml", ["slug=hagen-denoise", "seed=42"])
    y, x, sigma, pick = pairs(cfg)
    t = sigma / (1 + sigma)
    sets = {"noisy": y}
    for run, path in ckpts.items():
        net = build(cfg.model)
        net.load_state_dict(torch.load(path, map_location="cpu")["ema"])
        net = net.cuda().eval()
        z = (y / (1 + sigma)).split(BATCH)
        for k in STEPS:
            sets[f"run{run}_jump{k}"] = torch.cat([jump(net, b.cuda(), t, k).cpu() for b in z])
        sets[f"run{run}_posterior_mean"] = torch.cat([posterior_mean(net, b.cuda(), t).cpu() for b in z])
    ref = hagen.final_reference(cfg)["stats"]
    feats = lambda v: torch.cat([FEATURES["inception"](hagen.to_images(c))[0].cpu() for c in v.split(256)])
    arrays, table = {"index": pick.numpy(), "sigma": np.float64(sigma)}, {}
    for name, v in sets.items():
        p, s = psnr(v, x), ssim(v.double(), x.double())
        arrays[f"psnr_{name}"], arrays[f"ssim_{name}"] = p.numpy(), s.numpy()
        se = lambda a: float(a.std() / len(a) ** 0.5)
        table[name] = {"psnr": float(p.mean()), "psnr_se": se(p), "ssim": float(s.mean()), "ssim_se": se(s),
                       "fid": fid_scores(feats(v), ref)["fid"]}
        arrays[f"example_{name}"] = v[:EXAMPLES].numpy()
    table["long_exposure"] = {"fid": fid_scores(feats(x), ref)["fid"]}
    arrays["example_long_exposure"] = x[:EXAMPLES].numpy()
    np.savez(out / "denoise.npz", **arrays)
    (out / "denoise.json").write_text(json.dumps({"sigma": sigma, "t_sigma": t, "n": N, "table": table}, indent=1))
    print(json.dumps({"sigma": sigma, "t_sigma": t, "n": N, "table": table}), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), {2: sys.argv[2], 3: sys.argv[3]})
