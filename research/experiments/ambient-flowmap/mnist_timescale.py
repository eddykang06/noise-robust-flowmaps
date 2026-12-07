"""Positive-control timescale (lead, 2026-12-07): configs/mnist.yaml as on main (u-prediction, patch 4, full data,
batch 64, class-conditional with guidance), seed 42, trained by scripts.train in a subprocess; every EVERY steps the
checkpoint is scored with the EMA and the online weights: FID (the config's metric, N_SAMPLES) at the configured
1 and 2 steps, the attention gates' RMS (attn_scale, 0 at init), and a digit grid. One JSON line per point in
<out>/timescale.jsonl, written as each point lands.
    python mnist_timescale.py <out> <steps>"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from nrfm.config import load
from nrfm.datasets import mnist
from nrfm.metrics import METRICS
from nrfm.models import build
from nrfm.plots import image_grid
from nrfm.training import reference, samples

EVERY, N_SAMPLES = 5000, 2000


def score(cfg, state, ref, out: Path, step: int) -> dict:
    point = {"step": step}
    for key in ("ema", "net"):
        net = build(cfg.model)
        net.load_state_dict(state[key])
        net = net.cuda().eval()
        gates = torch.stack([b.attn_scale for b in [*net.shared_blocks, *net.u_heads]])
        with torch.no_grad():
            generated = samples(net, cfg, ref)
        point[key] = {"attn_scale_rms": round(gates.pow(2).mean().sqrt().item(), 5),
                      **{k: round(v, 3) for k, v in METRICS[cfg.metric["name"]](cfg, generated, ref).items()}}
        image_grid(mnist.to_images(ref.x[:16]), {s: mnist.to_images(g[:16]) for s, g in generated.items()},
                   out / f"digits-{key}-{step}.png")
    return point


def main(out: Path, steps: int):
    out.mkdir(parents=True, exist_ok=True)
    overrides = ["slug=mnist-timescale", "seed=42", f"train.steps={steps}", f"train.eval_every={EVERY}",
                 f"metric.n_samples={N_SAMPLES}", f"out_root={out}", f"runs_dir={out}/runs"]
    cfg = load("configs/mnist.yaml", overrides)
    ref = reference(cfg).to("cuda")
    proc = subprocess.Popen([sys.executable, "-m", "scripts.train", "--config", "configs/mnist.yaml", *overrides])
    done = set()
    while True:
        finished = proc.poll() is not None
        for ckpt in (out / cfg.slug).glob("*/ckpt.pt"):
            if time.time() - ckpt.stat().st_mtime < 20 and not finished:
                continue
            shutil.copy(ckpt, out / "ckpt-copy.pt")
            state = torch.load(out / "ckpt-copy.pt", map_location="cpu")
            if state["step"] % EVERY == 0 and state["step"] not in done:
                done.add(state["step"])
                point = score(cfg, state, ref, out, state["step"])
                print(json.dumps(point), flush=True)
                with open(out / "timescale.jsonl", "a") as f:
                    f.write(json.dumps(point) + "\n")
                yield
        if finished:
            return
        time.sleep(15)


if __name__ == "__main__":
    for _ in main(Path(sys.argv[1]), int(sys.argv[2])):
        pass
