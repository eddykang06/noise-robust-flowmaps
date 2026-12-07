"""W2S memorization pilot on Modal (human-approved 2026-12-07, hard cap $60; env Noise-Robust-Flow-Maps).
The image holds main (TREE), w2s_pilot.py and the averages from w2s_tiles.py (PILOT); a Volume holds NRFM_DATA/OUT.
`--mode dry`: arm A on 1 x H100 at 32 per GPU (the full run's per-GPU load; 128 on one H100 ran out of memory) for
200 steps (snapshots every 100), then the evaluation: a cheap end-to-end check.
`--mode full` (`--mode A` or `B`: that arm alone): arms A and B in parallel, each 4 x H100, global batch 128, 20k steps, snapshots at every 5k (train()
checkpoints at eval_every; each new ckpt.pt is copied once complete); then each arm's evaluation on 1 x H100.
256 x 256 tiles, iMF-B/2 at patch 16 (256 tokens), objective noise_robust_imf_d8 (w2s_pilot.py).
Cost bound from the timeouts: 2 x 4 x $4.29 x 93/60 + 2 x $4.29 x 20/60 + CPU and memory, about $59.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_pilot.py --mode dry"""
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

TREE = "/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/cifar-cleanup"   # main 96ba33e
PILOT = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/pilot"
HERE = Path(__file__).parent
OUT = Path("/vol/out/pilot")
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "OMP_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}

app = modal.App("nrfm-w2s-pilot")
vol = modal.Volume.from_name("nrfm-w2s-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=[".git", "**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "w2s_pilot.py", "/repo/w2s_pilot.py")
         .add_local_dir(PILOT, "/pilot"))


def overrides(arm, steps, every, batch):
    return [f"slug=w2s-pilot-{arm}", "seed=42", "data.name=w2s_pilot", "corruption={clean_frac: 1.0, ops: []}",
            "model.input_size=256", "model.patch_size=16", "objective.name=noise_robust_imf_d8", f"train.batch_size={batch}", f"train.steps={steps}",
            f"train.eval_every={every}", f"train.log_every={min(500, every)}", "metric.n_samples=2000",
            "sampler.steps=[1, 8]", "sampler.batch=500", f"out_root={OUT}", f"runs_dir={OUT}/runs"]


def sh(cmd):
    out = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"], cwd="/repo", capture_output=True, text=True)
    print(out.stdout[-3000:], out.stderr[-3000:], flush=True)
    out.check_returncode()
    return out.stdout


@app.function(image=image, volumes={"/vol": vol}, timeout=1800, cpu=2, memory=8192)
def prepare():
    (Path(ENV["NRFM_DATA"]) / "w2s").mkdir(parents=True, exist_ok=True)
    for f in ("averages.npy", "w2s-split.json"):   # always: the image's copy is the current filter's
        shutil.copy(f"/pilot/{f}", Path(ENV["NRFM_DATA"]) / "w2s" / f)
    if not Path("/vol/data/weights/inception-2015-12-05.pt").exists():
        sh("python -m scripts.prepare_data inception")
    sh("python -c 'from src.similarity import dinov2; dinov2()'")   # DINOv2 code and weights into the data root
    vol.commit()


def snapshotter(arm, stop):
    """Copies each completed checkpoint of the arm's run to ckpt-step<n>.pt."""
    import torch
    seen = None
    while not stop.is_set():
        for ckpt in (OUT / f"w2s-pilot-{arm}").glob("*/ckpt.pt"):
            st = ckpt.stat()
            if (st.st_mtime, st.st_size) != seen and time.time() - st.st_mtime > 30:
                seen = (st.st_mtime, st.st_size)
                tmp = ckpt.with_name("ckpt-copy.tmp")
                shutil.copy(ckpt, tmp)
                step = int(torch.load(tmp, map_location="cpu")["step"])
                tmp.rename(ckpt.with_name(f"ckpt-step{step}.pt"))
                print(f"snapshot step {step}", flush=True)
        stop.wait(15)


def run_arm(arm, steps, every, gpus):   # 32 per GPU: global 128 on 4 GPUs
    stop = threading.Event()
    threading.Thread(target=snapshotter, args=(arm, stop), daemon=True).start()
    t0 = time.time()
    log = sh(f"torchrun --standalone --nproc_per_node {gpus} w2s_pilot.py train {arm} "
             + " ".join(f"'{o}'" for o in overrides(arm, steps, every, 32 * gpus))
             + " 2>&1 | while IFS= read -r l; do echo \"$(date +%s.%N) $l\"; done")
    time.sleep(50)   # the last checkpoint: complete and copied
    stop.set()
    vol.commit()
    t = {int(w[2]): float(w[0]) for w in (l.split() for l in log.splitlines()) if len(w) > 4 and w[1] == "step" and w[4] == "loss"}
    ks = sorted(t)
    run = max((OUT / f"w2s-pilot-{arm}").glob("*/ckpt.pt"), key=lambda p: p.stat().st_mtime).parent
    return {"arm": arm, "run": str(run), "gpus": gpus, "wall_s": round(time.time() - t0),
            "s_per_step": (t[ks[-1]] - t[ks[1]]) / (ks[-1] - ks[1]) if len(ks) > 2 else None,
            "evals": [l for l in log.splitlines() if " fid@" in l]}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=1200, cpu=4, memory=32768)
def train_dry(arm):
    return run_arm(arm, 200, 100, 1)


@app.function(image=image, gpu="H100:4", volumes={"/vol": vol}, timeout=93 * 60, cpu=8, memory=98304)
def train_full(arm):
    return run_arm(arm, 20000, 5000, 4)


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=100 * 60, cpu=4, memory=32768)
def train_single(arm):   # 1 x H100 at 32 (global batch 32): 4 x H100 did not start in the workspace (2026-12-07)
    return run_arm(arm, 20000, 5000, 1)


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=1200, cpu=4, memory=65536)
def evaluate(arm, run, steps):
    vol.reload()
    run = Path(run)
    snaps = [run / f"ckpt-step{s}.pt" for s in steps if (run / f"ckpt-step{s}.pt").exists()]
    out = run / "eval"
    sh(f"python w2s_pilot.py evaluate {run} {out} " + " ".join(map(str, snaps)))
    vol.commit()
    return {p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".json", ".png")}


@app.local_entrypoint()
def main(mode: str = "dry"):
    dest = HERE / "figures" / ("w2s-pilot-dry" if mode == "dry" else "w2s-pilot")
    dest.mkdir(parents=True, exist_ok=True)
    prepare.remote()
    if mode == "dry":
        runs = [train_dry.remote("A")]
        files = [evaluate.remote("A", runs[0]["run"], [100, 200])]
    else:   # "full": both arms in parallel; "A" or "B": that arm alone on 4 GPUs; "A1" or "B1": on 1 GPU
        calls = ([train_single.spawn(mode[0])] if mode.endswith("1") else
                 [train_full.spawn(a) for a in (("A", "B") if mode == "full" else (mode,))])
        runs = [c.get() for c in calls]
        files = [c.get() for c in [evaluate.spawn(r["arm"], r["run"], [5000, 10000, 20000]) for r in runs]]
    for f in files:
        for name, data in f.items():
            (dest / name).write_bytes(data)
    print(runs)
