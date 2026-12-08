"""A run trained by scripts.train in a subprocess, scored at every eval point with the EMA and the online weights:
the config's metric (FID vs the dataset's reference, e.g. Hagen test tiles) at the configured sampler steps, the
attention gates' RMS (attn_scale, for models that have them) and a sample grid under the reference images; one JSON line per point in
<out>/scores.jsonl, written as each lands (the caller can persist it); a grid of training samples once.
Generalises mnist_timescale.py (MNIST positive control) to any config. `main` trains and scores in one process on one
GPU; when training fills the GPU, train elsewhere and call `setup`, `score` and `record` on saved checkpoints.
    python pilot_scores.py <config> <out> [override ...]   (train.eval_every sets the points)"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from nrfm.config import load
from nrfm.datasets import DATASETS
from nrfm.metrics import METRICS
from nrfm.models import build
from nrfm.plots import image_grid
from nrfm.training import build_dataset, reference, samples


def score(cfg, state, ref, images, out: Path, step: int) -> dict:
    point = {"step": step}
    for key in ("ema", "net"):
        net = build(cfg.model)
        net.load_state_dict(state[key])
        net = net.cuda().eval()
        gates = [p for n, p in net.named_parameters() if n.endswith("attn_scale")]   # imfDiT's; a U-Net has none
        with torch.no_grad():
            generated = samples(net, cfg, ref)
        point[key] = {**({"attn_scale_rms": round(torch.cat(gates).pow(2).mean().sqrt().item(), 5)} if gates else {}),
                      **{k: round(v, 3) for k, v in METRICS[cfg.metric["name"]](cfg, generated, ref).items()}}
        image_grid(images(ref.x[:12]), {s: images(g[:12]) for s, g in generated.items()},
                   out / f"samples-{key}-{step}.png", top="test tiles")
    return point


def setup(config: str, out: Path, overrides: list[str]):
    """The run's config, its reference batch on the GPU, the image map, and a grid of training samples (once)."""
    out.mkdir(parents=True, exist_ok=True)
    cfg = load(config, [*overrides, f"out_root={out}", f"runs_dir={out}/runs"])
    images = DATASETS[cfg.data["name"]].to_images
    if not (out / "training.png").exists():
        data = build_dataset(cfg)
        pick = data[torch.randperm(len(data), generator=torch.Generator().manual_seed(3))[:12]]
        image_grid(images((pick.crop() if hasattr(pick, "crop") else pick).x), {}, out / "training.png",
                   top="training tiles")
    return cfg, reference(cfg).to("cuda"), images


def record(out: Path, point: dict):
    print(json.dumps(point), flush=True)
    with open(out / "scores.jsonl", "a") as f:
        f.write(json.dumps(point) + "\n")


def main(config: str, out: Path, overrides: list[str]):
    cfg, ref, images = setup(config, out, overrides)
    proc = subprocess.Popen([sys.executable, "-m", "scripts.train", "--config", config, *overrides,
                             f"out_root={out}", f"runs_dir={out}/runs"])
    done = set()
    while True:
        finished = proc.poll() is not None
        for ckpt in (out / cfg.slug).glob("*/ckpt.pt"):
            if time.time() - ckpt.stat().st_mtime < 20 and not finished:
                continue
            shutil.copy(ckpt, out / "ckpt-copy.pt")
            state = torch.load(out / "ckpt-copy.pt", map_location="cpu")
            if state["step"] not in done:
                done.add(state["step"])
                record(out, score(cfg, state, ref, images, out, state["step"]))
                yield
        if finished:
            if proc.returncode:
                raise RuntimeError(f"scripts.train exited with {proc.returncode}")
            return
        time.sleep(15)


if __name__ == "__main__":
    for _ in main(sys.argv[1], Path(sys.argv[2]), sys.argv[3:]):
        pass
