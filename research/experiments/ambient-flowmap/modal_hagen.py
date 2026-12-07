"""Hagen 20x actin viability pilot on Modal (brief, 2026-12-07; cap $20; env Noise-Robust-Flow-Maps).
Arms, each on 1 x H100: A = 10% of the train fields clean (8 fields), no noisy data (memorization); B = all 80 train
fields clean (learnability). scripts.train on configs/hagen.yaml (x-prediction iMF-B at patch 32, dihedral), seed 42,
batch 32, 20k steps; train() checkpoints at eval_every 5000 and each new ckpt.pt is copied once complete; then
hagen_pilot.py on the 5k/10k/20k snapshots. The image holds the PR tree (TREE); the volume holds the weights
(from the W2S pilot) and the assembled Hagen arrays (uploaded once from DATA).
Cost bound from the timeouts at $4.29/h per H100: 2 x 95/60 + 2 x 25/60 = 4.0 h, $17.2, plus CPU and memory.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_hagen.py"""
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

TREE = "/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/xpred"   # claude/x-prediction
DATA = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-data/hagen"
HERE = Path(__file__).parent
OUT = Path("/vol/out/hagen-pilot")
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
ARMS = {"A": ["data.clean_frac=0.1", "data.keep_noisy=false"], "B": ["data.clean_frac=1.0"]}

app = modal.App("nrfm-hagen-pilot")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=[".git", "**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "hagen_pilot.py", "/repo/hagen_pilot.py"))


def sh(cmd):
    out = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"], cwd="/repo", capture_output=True, text=True)
    print(out.stdout[-3000:], out.stderr[-3000:], flush=True)
    out.check_returncode()
    return out.stdout


def snapshotter(arm, stop):
    """Copies each completed checkpoint of the arm's run to ckpt-step<n>.pt."""
    import torch
    seen = None
    while not stop.is_set():
        for ckpt in (OUT / f"hagen-pilot-{arm}").glob("*/ckpt.pt"):
            st = ckpt.stat()
            if (st.st_mtime, st.st_size) != seen and time.time() - st.st_mtime > 30:
                seen = (st.st_mtime, st.st_size)
                tmp = ckpt.with_name("ckpt-copy.tmp")
                shutil.copy(ckpt, tmp)
                step = int(torch.load(tmp, map_location="cpu")["step"])
                tmp.rename(ckpt.with_name(f"ckpt-step{step}.pt"))
                print(f"snapshot step {step}", flush=True)
        stop.wait(15)


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=95 * 60, cpu=4, memory=32768)
def train(arm):
    stop = threading.Event()
    threading.Thread(target=snapshotter, args=(arm, stop), daemon=True).start()
    t0 = time.time()
    log = sh(f"python -m scripts.train --config configs/hagen.yaml slug=hagen-pilot-{arm} seed=42 " + " ".join(ARMS[arm])
             + f" train.steps=20000 train.eval_every=5000 train.log_every=500 'sampler.steps=[1, 8]' metric.n_samples=500"
             + f" out_root={OUT} runs_dir={OUT}/runs 2>&1")
    time.sleep(50)   # the last checkpoint: complete and copied
    stop.set()
    vol.commit()
    run = max((OUT / f"hagen-pilot-{arm}").glob("*/ckpt.pt"), key=lambda p: p.stat().st_mtime).parent
    return {"arm": arm, "run": str(run), "wall_s": round(time.time() - t0),
            "log": [l for l in log.splitlines() if " fid@" in l or "step 20000" in l]}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=25 * 60, cpu=4, memory=65536)
def evaluate(run):
    vol.reload()
    run = Path(run)
    snaps = [run / f"ckpt-step{s}.pt" for s in (5000, 10000, 20000) if (run / f"ckpt-step{s}.pt").exists()]
    out = run / "eval"
    sh(f"python hagen_pilot.py {run} {out} " + " ".join(map(str, snaps)))
    vol.commit()
    return {p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".json", ".png")}


@app.local_entrypoint()
def main():
    try:
        vol.listdir("data/hagen/meta.json")
    except modal.exception.NotFoundError:
        with vol.batch_upload() as up:
            for f in ("clean.npy", "noisy.npy", "meta.json"):
                up.put_file(f"{DATA}/{f}", f"data/hagen/{f}")
    runs = [c.get() for c in [train.spawn(a) for a in ARMS]]
    print(runs)
    dest = HERE / "figures" / "hagen-pilot"
    dest.mkdir(parents=True, exist_ok=True)
    for files in [c.get() for c in [evaluate.spawn(r["run"]) for r in runs]]:
        for name, data in files.items():
            (dest / name).write_bytes(data)
