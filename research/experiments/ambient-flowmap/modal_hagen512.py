"""MeanFlow U-Net on Hagen at native 512 x 512, learnability check (brief 2026-12-09; human: Modal 1 x H100, cap $30 total
including scoring). Setup exactly as the 256 check except data.average=1 and the network (mf_unet_hagen512, branch
claude/hagen512) and batch, sized by `--mode size`. Containers: 4 CPUs and 32 GB, the size whose H100 rate was
measured ($4.6/h); the 256 check overran by budgeting that rate on 8 CPUs / 64 GB.
`--mode size`: SIZE_STEPS steps at BATCH, step time from the log and peak GPU memory from nvidia-smi every 10 s.
`--mode check`: STEPS steps; the H100 only trains (its in-loop evaluation cut to 64 samples at 1 step) and copies each
checkpoint to ckpt-step<n>.pt; each snapshot's EMA weights are scored on their own H100 at 1, 2 and 4 steps against
2,000 clean 512 test tiles (FID, precision, recall), with a grid and full-resolution tiles {real,s1,s2,s4}-NN.png.
At each snapshot the entrypoint reads Modal's billing for this app and stops training at STOP_AT, so the cap holds.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_hagen512.py --mode size"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen512-tree"   # claude/hagen512
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
BATCH, STEPS, SIZE_STEPS, CAP, STOP_AT = 16, 20000, 300, 30.0, 28.0
OUT = Path("/vol/out/hagen512")
COMMON = ["seed=42", "data.clean_frac=1.0", "data.average=1", "model.name=mf_unet_hagen512", "train.ema=0.999"]

app = modal.App("nrfm-hagen512")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "pilot_scores.py", "/opt/pilot/pilot_scores.py"))


def train_overrides(name, steps, every):
    return [f"slug=hagen512-{name}", *COMMON, f"train.batch_size={BATCH}", f"train.steps={steps}",
            f"train.eval_every={every}", f"train.log_every={min(100, every)}", "metric.n_samples=64",
            "sampler.steps=[1]", f"out_root={OUT / name}", f"runs_dir={OUT / name}/runs"]


def snapshot(out: Path, slug: str):
    """Copies the run's checkpoint to <out>/ckpt-step<n>.pt; returns n, or None if that step is already copied."""
    import torch
    for ckpt in (out / slug).glob("*/ckpt.pt"):
        shutil.copy(ckpt, out / "ckpt-copy.tmp")
        step = int(torch.load(out / "ckpt-copy.tmp", map_location="cpu")["step"])
        if not (out / f"ckpt-step{step}.pt").exists():
            (out / "ckpt-copy.tmp").rename(out / f"ckpt-step{step}.pt")
            return step
    return None


def gpu_peak(stop, peak):
    while not stop.is_set():
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()
        peak[0] = max(peak[0], int(used[0]) if used else 0)
        stop.wait(10)


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=int(5.5 * 3600), cpu=4, memory=32768)
def train(name, steps, every):
    os.chdir("/repo")
    out, slug = OUT / name, f"hagen512-{name}"
    out.mkdir(parents=True, exist_ok=True)
    snapshot(out, slug)
    vol.commit()
    stop, peak = threading.Event(), [0]
    threading.Thread(target=gpu_peak, args=(stop, peak), daemon=True).start()
    proc = subprocess.Popen([sys.executable, "-m", "scripts.train", "--config", "configs/hagen.yaml",
                             *train_overrides(name, steps, every)])
    copied = {}
    while proc.poll() is None:
        time.sleep(30)
        for ckpt in (out / slug).glob("*/ckpt.pt"):
            mtime = ckpt.stat().st_mtime
            if mtime != copied.get(ckpt) and time.time() - mtime > 30:
                copied[ckpt] = mtime
                if snapshot(out, slug) is not None:
                    vol.commit()
    stop.set()
    snapshot(out, slug)
    vol.commit()
    print(f"peak GPU memory {peak[0]} MiB", flush=True)
    if proc.returncode:
        raise RuntimeError(f"scripts.train exited with {proc.returncode} (peak GPU memory {peak[0]} MiB)")


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=60 * 60, cpu=4, memory=32768)
def score(name, step):
    """The snapshot's EMA weights at 1, 2 and 4 steps from one seeded noise, against 2,000 clean test tiles."""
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
    cfg, ref, images = setup("configs/hagen.yaml", out, [f"slug=hagen512-{name}", *COMMON, "metric.n_samples=2000"])
    cfg = replace(cfg, sampler={**cfg.sampler, "steps": [1, 2, 4]})
    net = build(cfg.model)
    net.load_state_dict(torch.load(out / f"ckpt-step{step}.pt", map_location="cpu")["ema"])
    with torch.no_grad():
        generated = samples(net.cuda().eval(), cfg, ref)
    record(out, {"step": step, "ema": {k: round(v, 3) for k, v in METRICS[cfg.metric["name"]](cfg, generated, ref).items()}})
    image_grid(images(ref.x[:12]), {s: images(g[:12]) for s, g in generated.items()}, out / f"samples-ema-{step}.png",
               top="test tiles")
    tiles = out / f"tiles-{step}"
    tiles.mkdir(exist_ok=True)
    for tag, x in {"real": ref.x[:12], **{f"s{s}": g[:12] for s, g in generated.items()}}.items():
        for i, im in enumerate(images(x.cpu())):
            Image.fromarray(im[0].numpy()).save(tiles / f"{tag}-{i:02d}.png")
    vol.commit()


def spent() -> float:
    """This app's Modal spend so far: the posted (complete) UTC days since the start, plus today's partial bucket."""
    total = 0.0
    for args in (["--start", "2026-12-09"], ["--for", "today"]):
        rows = json.loads(subprocess.run([os.path.expanduser("~/.local/bin/modal"), "billing", "report", *args, "--json"],
                                         capture_output=True, text=True).stdout or "[]")
        total += sum(float(r["cost"]) for r in rows if r.get("description") == "nrfm-hagen512")
    return total


@app.local_entrypoint()
def main(mode: str = "size"):
    if mode == "size":
        train.remote("size", SIZE_STEPS, SIZE_STEPS)
        return
    run, scorers, seen = train.spawn("check", STEPS, 5000), [], set()
    while True:
        try:
            run.get(timeout=0)
            finished = True
        except (TimeoutError, modal.exception.TimeoutError):
            finished = False
        except Exception as e:
            print(f"training stopped: {e!r}", flush=True)
            finished = True
        steps = {int(e.path.split("ckpt-step")[1].split(".")[0]) for e in vol.listdir("out/hagen512/check")
                 if "ckpt-step" in e.path}
        for s in sorted(steps - seen):
            cost = spent()
            print(f"snapshot {s}: spent ${cost:.2f} of ${CAP:.0f}", flush=True)
            scorers.append((s, score.spawn("check", s)))
            if cost >= STOP_AT and not finished:
                print(f"stopping training at ${cost:.2f} (stop at ${STOP_AT:.0f}, cap ${CAP:.0f})", flush=True)
                run.cancel()
                finished = True
        seen |= steps
        if finished:
            break
        time.sleep(120)
    for s, c in scorers:
        try:
            c.get()
        except Exception as e:
            print(f"scoring step {s} failed: {e!r}", flush=True)
