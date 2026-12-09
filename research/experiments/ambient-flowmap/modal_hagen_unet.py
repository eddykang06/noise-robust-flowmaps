"""MeanFlow U-Net learnability check on Hagen (brief 2026-12-08; human: Modal 1 x H100, cap $25).
configs/hagen.yaml as on its PR branch (mf_unet_hagen256, noise_robust_mf with MF's recipe, 2 x 2-averaged 256 tiles,
train.dihedral). Here: all 80 train fields clean, seed 42, batch 64, EMA 0.999 (MF's 0.9999 lags in short runs) and the
online weights scored every 5k. Training fills the H100, so it only trains, copying each checkpoint to
ckpt-step<n>.pt (a resumed run snapshots its existing checkpoint first); each snapshot is scored on its own L4
(pilot_scores.py: FID vs 2000 test tiles at 1 and 2 steps, sample grids under test tiles, a training-tile grid).
Tree: a clone of the PR branch with .git.
`--mode time`: 300 steps on the H100 (scored there), for the step time over steps 100-300.
`--mode check`: STEPS steps. `--mode steps4`: the final EMA snapshot at 1, 2 and 4 steps, on one L4. `--mode memo`: memorization.py on the final snapshot, on one L4 (45-min timeout). Cost bound: the training timeout (3.5 h x $4.6/h, the run resumes from its 5k
checkpoint) plus 30 min per scoring L4 at $1.1/h.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_hagen_unet.py --mode check"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-unet-tree"   # claude/nn-tiles
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
COMMON = ["seed=42", "data.clean_frac=1.0", "train.batch_size=64", "train.ema=0.999", "metric.n_samples=2000",
          "sampler.steps=[1, 2]"]
STEPS = 20000   # 0.765 s/step measured at batch 64: 30k (6.4 h, ~$29) exceeds the $25 cap; 20k is ~$21
OUT = Path("/vol/out/hagen-unet")

app = modal.App("nrfm-hagen-unet")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "pilot_scores.py", "/opt/pilot/pilot_scores.py")
         .add_local_file(HERE / "memorization.py", "/opt/pilot/memorization.py"))


def overrides(name, steps, every):
    return [f"slug=hagen-unet-{name}", *COMMON, f"train.steps={steps}", f"train.eval_every={every}",
            f"train.log_every={min(100, every)}", f"out_root={OUT / name}", f"runs_dir={OUT / name}/runs"]


def snapshot(out: Path, slug: str):
    """Copies the run's checkpoint to <out>/ckpt-step<n>.pt once it is complete; returns n (None if no new one)."""
    import torch
    for ckpt in (out / slug).glob("*/ckpt.pt"):
        shutil.copy(ckpt, out / "ckpt-copy.tmp")
        step = int(torch.load(out / "ckpt-copy.tmp", map_location="cpu")["step"])
        if not (out / f"ckpt-step{step}.pt").exists():
            (out / "ckpt-copy.tmp").rename(out / f"ckpt-step{step}.pt")
            return step
    return None


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=int(3.5 * 3600), cpu=8, memory=65536)
def train(name, steps, every):
    os.chdir("/repo")
    out, slug = OUT / name, f"hagen-unet-{name}"
    out.mkdir(parents=True, exist_ok=True)
    snapshot(out, slug)   # a resumed run's existing checkpoint
    vol.commit()
    proc = subprocess.Popen([sys.executable, "-m", "scripts.train", "--config", "configs/hagen.yaml",
                             *overrides(name, steps, every)])
    copied = {c: c.stat().st_mtime for c in (out / slug).glob("*/ckpt.pt")}
    while proc.poll() is None:
        time.sleep(30)
        for ckpt in (out / slug).glob("*/ckpt.pt"):   # a new checkpoint, settled for 30 s
            mtime = ckpt.stat().st_mtime
            if mtime != copied.get(ckpt) and time.time() - mtime > 30:
                copied[ckpt] = mtime
                if snapshot(out, slug) is not None:
                    vol.commit()
    snapshot(out, slug)
    vol.commit()
    if proc.returncode:
        raise RuntimeError(f"scripts.train exited with {proc.returncode}")


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def score(name, step):
    import torch
    os.chdir("/repo")
    sys.path.insert(0, "/opt/pilot")
    from pilot_scores import record, score as scored, setup
    vol.reload()
    out = OUT / name
    cfg, ref, images = setup("configs/hagen.yaml", out, overrides(name, STEPS, 5000)[:-2])
    record(out, scored(cfg, torch.load(out / f"ckpt-step{step}.pt", map_location="cpu"), ref, images, out, step))
    vol.commit()


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=30 * 60, cpu=8, memory=65536)
def time_steps():
    os.chdir("/repo")
    sys.path.insert(0, "/opt/pilot")
    from pilot_scores import main as scored
    for _ in scored("configs/hagen.yaml", OUT / "time", overrides("time", 300, 300)[:-2]):
        vol.commit()


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=45 * 60, cpu=8, memory=65536)
def memo(name, step):
    os.chdir("/repo")
    vol.reload()
    out = OUT / name
    subprocess.run([sys.executable, "/opt/pilot/memorization.py", "configs/hagen.yaml", str(out / f"ckpt-step{step}.pt"),
                    str(out / "memorization"), *overrides(name, STEPS, 5000)[:-2]], check=True)
    vol.commit()


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def steps4(name, step):
    """The EMA snapshot at 1, 2 and 4 steps from the same noise (human-approved, 2026-12-08): scores appended to
    scores.jsonl, the grid samples-ema-<step>.png with a 4-step row, and the 12 real tiles and samples as full-resolution
    PNGs in tiles-<step>/{real,s1,s2,s4}-NN.png."""
    import json
    from dataclasses import replace
    import torch
    from PIL import Image
    os.chdir("/repo")
    sys.path.insert(0, "/opt/pilot")
    from pilot_scores import record, setup
    from nrfm.metrics import METRICS
    from nrfm.models import build
    from nrfm.plots import image_grid
    from nrfm.training import samples
    vol.reload()
    out = OUT / name
    cfg, ref, images = setup("configs/hagen.yaml", out, overrides(name, STEPS, 5000)[:-2])
    cfg = replace(cfg, sampler={**cfg.sampler, "steps": [1, 2, 4]})
    net = build(cfg.model)
    net.load_state_dict(torch.load(out / f"ckpt-step{step}.pt", map_location="cpu")["ema"])
    with torch.no_grad():
        generated = samples(net.cuda().eval(), cfg, ref)   # one seeded noise for every step count
    record(out, {"step": step, "ema": {k: round(v, 3) for k, v in METRICS[cfg.metric["name"]](cfg, generated, ref).items()},
                 "evaluation": "1, 2 and 4 steps, same noise"})
    image_grid(images(ref.x[:12]), {s: images(g[:12]) for s, g in generated.items()}, out / f"samples-ema-{step}.png",
               top="test tiles")
    tiles = out / f"tiles-{step}"
    tiles.mkdir(exist_ok=True)
    for tag, x in {"real": ref.x[:12], **{f"s{s}": g[:12] for s, g in generated.items()}}.items():
        for i, im in enumerate(images(x.cpu())):
            Image.fromarray(im[0].numpy()).save(tiles / f"{tag}-{i:02d}.png")
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "time"):
    if mode == "steps4":   # the 20k EMA snapshot at 1, 2 and 4 steps (one L4)
        steps4.remote("check", STEPS)
        return
    if mode == "memo":   # the final snapshot's memorization check (memorization.py), on one L4
        memo.remote("check", STEPS)
        return
    if mode == "time":
        time_steps.remote()
        return
    run, scorers, seen = train.spawn("check", STEPS, 5000), [], set()
    while True:
        try:
            run.get(timeout=0)
            finished = True
        except (TimeoutError, modal.exception.TimeoutError):
            finished = False
        except Exception as e:
            print(f"training failed: {e!r}", flush=True)
            finished = True
        steps = {int(e.path.split("ckpt-step")[1].split(".")[0]) for e in vol.listdir("out/hagen-unet/check")
                 if "ckpt-step" in e.path}
        for s in sorted(steps - seen):
            print(f"scoring step {s}", flush=True)
            scorers.append((s, score.spawn("check", s)))
        seen |= steps
        if finished:
            break
        time.sleep(120)
    for s, c in scorers:
        try:
            c.get()
        except Exception as e:
            print(f"scoring step {s} failed: {e!r}", flush=True)
