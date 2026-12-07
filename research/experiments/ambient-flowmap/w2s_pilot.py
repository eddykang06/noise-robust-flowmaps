"""W2S memorization pilot (human-approved 2026-12-07; pilot only: no src/datasets/w2s.py, no change to main).
Question: with 8 clean FOVs, does the flow map memorize? Arms differ only in data: A = the 8 clean FOVs, B = all 76
training FOVs (w2s-split.json, from w2s_tiles.py). Clean data only (sigma = 0): 400-frame averages, 3 channels,
256 x 256 tiles at stride 32 (81 per field), background filter (w2s_tiles.py: a tile is dropped if its mean is below
mode + 3 robust background stds in every channel); test tiles from FOVs 81-120 at stride 32, filtered. Per channel
z-scored with the training FOVs' mean and std. The 8 dihedral symmetries: the tiles are stored once and objective
`noise_robust_imf_d8` applies a uniformly drawn symmetry to each sample before noise_robust_imf's loss, the same
training distribution as the 8x set at an eighth of the memory. Loader and objective are registered at runtime.
    torchrun ... w2s_pilot.py train <A|B> <key=value ...>      # configs/cifar10.yaml + overrides
    python w2s_pilot.py evaluate <run_dir> <out_dir> <snapshot.pt ...>
Evaluation per snapshot, at 1 and 8 sampling steps, 2,000 generated tiles: nearest-neighbour similarity to the arm's
training tiles in all 8 symmetries, in DINOv2 features and in pixel space (normalized correlation: cosine of tiles
centred on their own mean); the same for 2,000 test tiles (the baseline: median, IQR, % above 0.95); FID (Inception)
and energy distance (pixel space, normalized units) against all filtered test tiles."""
import json
import os
import subprocess
import sys
import types
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import torch

from src.data import Batch

TILE, STRIDE, N_EVAL = 256, 32, 2000
DATA = lambda: Path(os.environ["NRFM_DATA"]) / "w2s"


@cache
def meta():
    return json.loads((DATA() / "w2s-split.json").read_text())


@cache
def averages():
    return np.load(DATA() / "averages.npy", mmap_mode="r")


def tiles(fovs) -> torch.Tensor:
    """Filtered tiles [n, 3, 256, 256], z-scored per channel."""
    thr, s = np.array(meta()["background_threshold"]), meta()["stats"]
    out = []
    for f in fovs:
        img = np.asarray(averages()[f - 1])
        for i in range(0, 512 - TILE + 1, STRIDE):
            for j in range(0, 512 - TILE + 1, STRIDE):
                t = img[:, i:i + TILE, j:j + TILE]
                if not np.all(t.mean((1, 2)) < thr):
                    out.append(t)
    x = torch.from_numpy(np.stack(out))
    return (x - torch.tensor(s["mean"]).view(1, 3, 1, 1)) / torch.tensor(s["std"]).view(1, 3, 1, 1)


def symmetry(x: torch.Tensor, k) -> torch.Tensor:
    """Dihedral symmetry k in 0..7 (k >= 4: mirrored) of tiles x; k a tensor per sample or an int for all."""
    if isinstance(k, int):
        return torch.rot90(x.flip(-1) if k >= 4 else x, k % 4, (-2, -1))
    return torch.stack([symmetry(t, int(j)) for t, j in zip(x, k)])


def loss_d8(net, batch, **kw):
    from src.objectives import noise_robust_imf
    k = torch.randint(8, (len(batch.x),), device=batch.x.device)
    return noise_robust_imf.loss(net, replace(batch, x=symmetry(batch.x, k)), **kw)


def training_tiles(arm: str) -> torch.Tensor:
    return tiles(meta()["clean"] if arm == "A" else meta()["train"])


def build(cfg, gen):
    x = training_tiles(cfg.data["arm"])
    return Batch(x=x, sigma=torch.zeros(len(x)))


def reference(cfg, n, gen):
    x = tiles(meta()["test"])
    x = x[torch.randperm(len(x), generator=gen)[:n]]
    return Batch(x=x, sigma=torch.zeros(len(x)))


def to_images(x: torch.Tensor) -> torch.Tensor:
    """Normalized tiles -> uint8 [B, 3, H, W] on one fixed display range per channel (no per-tile stretch)."""
    s = meta()["stats"]
    view = lambda v: torch.tensor(v, device=x.device).view(1, 3, 1, 1)
    u = (x * view(s["std"]) + view(s["mean"]) - view(s["display_lo"])) / (view(s["display_hi"]) - view(s["display_lo"]))
    return (u.clamp(0, 1) * 255).round().to(torch.uint8)


def figure(cfg, data, ref, generated, path):
    from src.plots import image_grid
    image_grid(to_images(ref.x[:8]), {k: to_images(v[:8]) for k, v in generated.items()}, path)


def register():
    from src.datasets import DATASETS
    from src.objectives import OBJECTIVES
    DATASETS["w2s_pilot"] = types.SimpleNamespace(PIXELS=True, ON_DEVICE=False, build=build, reference=reference,
                                                  to_images=to_images, figure=figure)
    OBJECTIVES["noise_robust_imf_d8"] = loss_d8


def stats(s: torch.Tensor) -> dict:
    s = s.float()
    q = torch.quantile(s, torch.tensor([0.25, 0.5, 0.75, 0.95]))
    return {"median": round(float(q[1]), 4), "iqr": [round(float(q[0]), 4), round(float(q[2]), 4)],
            "p95": round(float(q[3]), 4), "pct_above_0.95": round(100 * float((s > 0.95).float().mean()), 2)}


def centred(x: torch.Tensor) -> torch.Tensor:
    x = x.flatten(1).float()
    return x - x.mean(1, keepdim=True)


def symmetric_chunks(train, embed, chunk=256):
    """embed() of every training tile in every symmetry, symmetry-major: index = k * len(train) + i."""
    for k in range(8):
        for c in train.split(chunk):
            yield embed(symmetry(c.cuda(), k))


@torch.no_grad()
def energy_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    def d(u, v):   # mean pairwise distance, in blocks
        return torch.stack([torch.cdist(x.flatten(1).float().cuda(), y.flatten(1).float().cuda()).sum()
                            for x in u.split(500) for y in v.split(500)]).sum() / (len(u) * len(v))
    return float(2 * d(a, b) - d(a, a) - d(b, b))


def evaluate(run_dir: Path, out: Path, snapshots: list[Path]):
    import yaml
    from src.config import Config, kwargs
    from src.metrics import frechet, inception_features
    from src.models import MODELS
    from src.plots import image_grid
    from src.similarity import dinov2_features, nearest
    from src.training import draw
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(**yaml.safe_load((run_dir / "config.yaml").read_text()))
    arm = cfg.data["arm"]
    train = training_tiles(arm)
    test_all = tiles(meta()["test"])
    test = test_all[torch.randperm(len(test_all), generator=torch.Generator().manual_seed(1))[:N_EVAL]]
    feats = {"dinov2": lambda x: dinov2_features(to_images(x)), "pixel": lambda x: centred(x).cuda()}
    train_dino = torch.cat(list(symmetric_chunks(train, feats["dinov2"]))).cpu()
    reference_of = {"dinov2": lambda: train_dino, "pixel": lambda: symmetric_chunks(train, feats["pixel"])}
    nn = lambda x, k: nearest(torch.cat([feats[k](c) for c in x.split(256)]), reference_of[k]())
    test_inc = inception_features(to_images(test_all))[0]
    base = {k: nn(test, k) for k in feats}
    report = {"arm": arm, "training_tiles": len(train), "training_tiles_with_symmetries": 8 * len(train),
              "test_tiles_all": len(test_all), "test_tiles_nn": len(test),
              "test_baseline": {k: stats(v[0]) for k, v in base.items()}, "snapshots": {}}
    arrays = {f"test_{k}": v[0].numpy() for k, v in base.items()}
    eps = torch.randn((N_EVAL, 3, TILE, TILE), generator=torch.Generator("cuda").manual_seed(0), device="cuda")
    tile_of = lambda j: symmetry(train[int(j) % len(train)], int(j) // len(train))
    for path in snapshots:
        state = torch.load(path, map_location="cpu")
        net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
        net.load_state_dict(state["ema"])
        net = net.cuda().eval()
        step = int(state["step"])
        for steps in (1, 8):
            g = draw(net, cfg, eps, steps, None, 1.0).cpu()
            sims = {k: nn(g, k) for k in feats}
            report["snapshots"][f"{step}@{steps}"] = {
                **{k: stats(v[0]) for k, v in sims.items()},
                "fid_vs_test": round(frechet(inception_features(to_images(g))[0], test_inc), 2),
                "energy_distance_vs_test": round(energy_distance(g, test_all), 4)}
            for k, v in sims.items():
                arrays[f"gen{step}_{steps}_{k}"], arrays[f"gen{step}_{steps}_{k}_index"] = v[0].numpy(), v[1].numpy()
            if path == snapshots[-1]:   # figure (3): generated tiles beside their nearest training tile (DINOv2)
                s, j = sims["dinov2"]
                top = s.argsort(descending=True)[:16]
                rand = torch.randperm(len(g), generator=torch.Generator().manual_seed(2))[:16]
                near = lambda idx: torch.stack([tile_of(j[i]) for i in idx])
                image_grid(to_images(g[top]), {"nearest training (most similar)": to_images(near(top)),
                                               "generated (random)": to_images(g[rand]),
                                               "nearest training (random)": to_images(near(rand))},
                           out / f"nearest-{arm}-step{step}-{steps}step.png", top="generated (most similar)")
        print(json.dumps(report["snapshots"], indent=1), flush=True)
    np.savez(out / f"arrays-{arm}.npz", **arrays)
    (out / f"memorization-{arm}.json").write_text(json.dumps(report, indent=1))
    image_grid(to_images(train[torch.randperm(len(train), generator=torch.Generator().manual_seed(3))[:16]]), {},
               out / f"training-tiles-{arm}.png", top=f"arm {arm}: training tiles")
    last = max(int(k.split("@")[0]) for k in report["snapshots"])
    for k in feats:   # figure (1): similarity histograms with scripts/nn_plot (one npz per curve)
        curves = {"test (baseline)": arrays[f"test_{k}"],
                  **{f"generated, {s} step{'s' * (s > 1)}": arrays[f"gen{last}_{s}_{k}"] for s in (1, 8)}}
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
