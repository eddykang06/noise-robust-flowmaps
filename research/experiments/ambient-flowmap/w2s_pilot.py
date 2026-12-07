"""W2S memorization pilot (human-approved 2026-12-07; pilot only: no src/datasets/w2s.py, no change to main).
Question: with 8 clean FOVs, does the flow map memorize? Arms differ only in data: A = the 8 clean FOVs, B = all 76
training FOVs (w2s-split.json, from w2s_tiles.py). Clean data only (sigma = 0): 400-frame averages, 3 channels,
64 x 64 tiles at stride 32 x 8 dihedral symmetries, background filter (w2s_tiles.py: a tile is dropped if its mean is
below mode + 3 robust background stds in every channel); test tiles (FOVs 81-120) at stride 64, filtered. Per channel z-scored with the
training FOVs' mean and std. The loader is registered into DATASETS at runtime.
    torchrun ... w2s_pilot.py train <A|B> <key=value ...>      # configs/cifar10.yaml + overrides
    python w2s_pilot.py evaluate <run_dir> <out_dir> <snapshot.pt ...>
Evaluation per snapshot, at 1 and 8 sampling steps, 2,000 generated tiles: nearest-neighbour similarity to the arm's
training tiles (all 8 symmetries) in DINOv2 features and in pixel space (normalized correlation: cosine of tiles
centred on their own mean); the same for 2,000 test tiles (baseline); median, 95th percentile, % above 0.95; FID
(Inception) and energy distance (pixel space, normalized units) against 2,000 test tiles."""
import json
import os
import subprocess
import sys
import types
from functools import cache
from pathlib import Path

import numpy as np
import torch

from src.data import Batch

TILE = 64
N_EVAL = 2000
DATA = lambda: Path(os.environ["NRFM_DATA"]) / "w2s"


@cache
def meta():
    return json.loads((DATA() / "w2s-split.json").read_text())


@cache
def averages():
    return np.load(DATA() / "averages.npy", mmap_mode="r")


def tiles(fovs, stride) -> np.ndarray:
    """Filtered tiles [n, 3, 64, 64] on the raw scale (codes / 65535)."""
    thr = np.array(meta()["background_threshold"])
    out = []
    for f in fovs:
        img = np.asarray(averages()[f - 1])
        for i in range(0, 512 - TILE + 1, stride):
            for j in range(0, 512 - TILE + 1, stride):
                t = img[:, i:i + TILE, j:j + TILE]
                if not np.all(t.mean((1, 2)) < thr):
                    out.append(t)
    return np.stack(out)


def normalize(x: np.ndarray) -> torch.Tensor:
    s = meta()["stats"]
    return (torch.from_numpy(x) - torch.tensor(s["mean"]).view(1, 3, 1, 1)) / torch.tensor(s["std"]).view(1, 3, 1, 1)


def dihedral(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.rot90(v, k, (-2, -1)) for v in (x, x.flip(-1)) for k in range(4)])


def training_tiles(arm: str) -> torch.Tensor:
    return dihedral(normalize(tiles(meta()["clean"] if arm == "A" else meta()["train"], 32)))


def build(cfg, gen):
    x = training_tiles(cfg.data["arm"])
    return Batch(x=x, sigma=torch.zeros(len(x)))


def reference(cfg, n, gen):
    x = normalize(tiles(meta()["test"], 64))
    x = x[torch.randperm(len(x), generator=gen)[:n]]
    return Batch(x=x, sigma=torch.zeros(len(x)))


def to_images(x: torch.Tensor) -> torch.Tensor:
    """Normalized tiles -> uint8 [B, 3, 64, 64] on one display stretch per channel."""
    s = meta()["stats"]
    view = lambda v: torch.tensor(v, device=x.device).view(1, 3, 1, 1)
    raw = x * view(s["std"]) + view(s["mean"])
    u = (raw - view(s["display_lo"])) / (view(s["display_hi"]) - view(s["display_lo"]))
    return (u.clamp(0, 1) * 255).round().to(torch.uint8)


def figure(cfg, data, ref, generated, path):
    from src.plots import image_grid
    image_grid(to_images(ref.x[:8]), {k: to_images(v[:8]) for k, v in generated.items()}, path)


def register():
    from src.datasets import DATASETS
    DATASETS["w2s_pilot"] = types.SimpleNamespace(PIXELS=True, ON_DEVICE=False, build=build, reference=reference,
                                                  to_images=to_images, figure=figure)


def stats(s: torch.Tensor) -> dict:
    s = s.float()
    return {"median": round(float(s.median()), 4), "p95": round(float(torch.quantile(s, 0.95)), 4),
            "pct_above_0.95": round(100 * float((s > 0.95).float().mean()), 2)}


def centred(x: torch.Tensor) -> torch.Tensor:
    x = x.flatten(1).float()
    return x - x.mean(1, keepdim=True)


@torch.no_grad()
def energy_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    d = lambda u, v: torch.cdist(u.flatten(1).float().cuda(), v.flatten(1).float().cuda()).mean()
    return float(2 * d(a, b) - d(a, a) - d(b, b))


def evaluate(run_dir: Path, out: Path, snapshots: list[Path]):
    from src.config import Config, kwargs
    from src.metrics import frechet, inception_features
    from src.models import MODELS
    from src.plots import image_grid
    from src.similarity import dinov2_features, nearest
    from src.training import draw
    import yaml
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    arm = cfg.data["arm"]
    train = training_tiles(arm)
    test = reference(cfg, N_EVAL, torch.Generator().manual_seed(1)).x
    feats = {"dinov2": lambda x: dinov2_features(to_images(x)), "pixel": centred}
    train_f = {k: torch.cat([f(c) for c in train.split(4096)]).cpu() for k, f in feats.items()}
    test_inc = inception_features(to_images(test))[0]
    base = {k: nearest(f(test), train_f[k]) for k, f in feats.items()}
    report = {"arm": arm, "training_tiles": len(train), "test_tiles": len(test),
              "test_baseline": {k: stats(v[0]) for k, v in base.items()}, "snapshots": {}}
    arrays = {f"test_{k}": v[0].numpy() for k, v in base.items()}
    gen = torch.Generator("cuda").manual_seed(0)
    eps = torch.randn((N_EVAL, 3, TILE, TILE), generator=gen, device="cuda")
    for path in snapshots:
        state = torch.load(path, map_location="cpu")
        net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
        net.load_state_dict(state["ema"])
        net = net.cuda().eval()
        step = int(state["step"])
        for steps in (1, 8):
            g = draw(net, cfg, eps, steps, None, 1.0)
            sims = {k: nearest(f(g), train_f[k]) for k, f in feats.items()}
            report["snapshots"][f"{step}@{steps}"] = {
                **{k: stats(v[0]) for k, v in sims.items()},
                "fid_vs_test": round(frechet(inception_features(to_images(g))[0], test_inc), 2),
                "energy_distance_vs_test": round(energy_distance(g, test), 4)}
            for k, v in sims.items():
                arrays[f"gen{step}_{steps}_{k}"], arrays[f"gen{step}_{steps}_{k}_index"] = v[0].numpy(), v[1].numpy()
            if path == snapshots[-1]:   # figure (3): generated tiles beside their nearest training tile (DINOv2)
                s, j = sims["dinov2"]
                top = s.argsort(descending=True)[:16]
                rand = torch.randperm(len(g), generator=torch.Generator().manual_seed(2))[:16]
                image_grid(to_images(g[top]), {"nearest training (most similar)": to_images(train[j[top]]),
                                               "generated (random)": to_images(g[rand]),
                                               "nearest training (random)": to_images(train[j[rand]])},
                           out / f"nearest-{arm}-step{step}-{steps}step.png", top="generated (most similar)")
        print(json.dumps(report["snapshots"], indent=1), flush=True)
    np.savez(out / f"arrays-{arm}.npz", **arrays)
    (out / f"memorization-{arm}.json").write_text(json.dumps(report, indent=1))
    image_grid(to_images(train[torch.randperm(len(train), generator=torch.Generator().manual_seed(3))[:16]]), {},
               out / f"training-tiles-{arm}.png", top=f"arm {arm}: training tiles")
    last = max(int(k.split("@")[0]) for k in report["snapshots"])
    for k in feats:   # figure (1): similarity histograms with scripts/nn_plot (one npz per curve)
        curves = {"test (baseline)": arrays[f"test_{k}"], **{f"generated, {s} step{'s' * (s > 1)}": arrays[f"gen{last}_{s}_{k}"]
                                                             for s in (1, 8)}}
        args = []
        for label, a in curves.items():
            f = out / f"curve-{arm}-{k}-{len(args)}.npz"
            np.savez(f, nn_clean_similarity=a)
            args.append(f"{label}={f}")
        subprocess.run([sys.executable, "-m", "scripts.nn_plot", str(out / f"hist-{arm}-{k}.png"), *args,
                        "--features", f"{k}, arm {arm}, step {last}"], check=True)


if __name__ == "__main__":
    register()
    if sys.argv[1] == "train":
        from src.config import load
        from src.training import train
        train(load("configs/cifar10.yaml", [f"data.arm={sys.argv[2]}", *sys.argv[3:]]))
    else:
        evaluate(Path(sys.argv[2]), Path(sys.argv[3]), [Path(p) for p in sys.argv[4:]])
