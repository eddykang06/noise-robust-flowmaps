"""Hagen 20x actin viability pilot on Modal (brief, 2026-12-07; cap $20 in all; env Noise-Robust-Flow-Maps).
Arms, each on 1 x H100: A = 10% of the train fields clean (8 fields), no noisy data (memorization); B = all 80 train
fields clean (learnability). scripts.train on configs/hagen.yaml (x-prediction iMF-B at patch 32, dihedral), seed 42,
batch 32, 20k steps; train() checkpoints at eval_every 5000 and each new ckpt.pt is copied once complete; then
hagen_pilot.py on the 5k/10k/20k snapshots. Each arm is its own call: one failing does not stop the other.
The image holds a standalone clone of claude/x-prediction with its .git (TREE: `git clone --depth 1`), so run records
carry the commit; the volume holds the weights (from the W2S pilot) and the Hagen arrays (uploaded once from DATA).
`--mode check`: the loss split by t (hagen_tbins.py) on the first launch's 5k checkpoints, and arm A end to end
for 20 steps (eval_every 10) through the run record and hagen_pilot.py. `--mode full`: the pilot.
Cost bound of the full pilot from the timeouts at $3.95/h per H100: 2 x 88/60 + 2 x 20/60 = 3.6 h, $14.2 (first launch
spent $3.06; 20k steps at the measured 0.216 s/step take 72 min).
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_hagen.py --mode check"""
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-pilot-tree"   # claude/x-prediction 66f3b56
DATA = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-data/hagen"
HERE = Path(__file__).parent
OUT = Path("/vol/out/hagen-pilot")
FIRST = {"A": OUT / "hagen-pilot-A/noise_robust_imf-s42-7483fe73", "B": OUT / "hagen-pilot-B/noise_robust_imf-s42-0416e3e8"}
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
ARMS = {"A": ["data.clean_frac=0.1", "data.keep_noisy=false"], "B": ["data.clean_frac=1.0"]}

app = modal.App("nrfm-hagen-pilot")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "hagen_pilot.py", "/opt/pilot/hagen_pilot.py")
         .add_local_file(HERE / "hagen_tbins.py", "/opt/pilot/hagen_tbins.py"))


def sh(cmd):
    out = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"], cwd="/repo", capture_output=True, text=True)
    print(out.stdout[-6000:], out.stderr[-3000:], flush=True)
    out.check_returncode()
    return out.stdout


def snapshotter(slug, stop):
    """Copies each completed checkpoint of the run to ckpt-step<n>.pt."""
    import torch
    seen = None
    while not stop.is_set():
        for ckpt in (OUT / slug).glob("*/ckpt.pt"):
            st = ckpt.stat()
            if (st.st_mtime, st.st_size) != seen and time.time() - st.st_mtime > 30:
                seen = (st.st_mtime, st.st_size)
                tmp = ckpt.with_name("ckpt-copy.tmp")
                shutil.copy(ckpt, tmp)
                step = int(torch.load(tmp, map_location="cpu")["step"])
                tmp.rename(ckpt.with_name(f"ckpt-step{step}.pt"))
                print(f"snapshot step {step}", flush=True)
        stop.wait(15)


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=88 * 60, cpu=4, memory=32768)
def train(arm, slug, steps, every):
    stop = threading.Event()
    threading.Thread(target=snapshotter, args=(slug, stop), daemon=True).start()
    t0 = time.time()
    log = sh(f"python -m scripts.train --config configs/hagen.yaml slug={slug} seed=42 " + " ".join(ARMS[arm])
             + f" train.steps={steps} train.eval_every={every} train.log_every={min(500, every)} 'sampler.steps=[1, 8]'"
             + f" metric.n_samples=500 out_root={OUT} runs_dir={OUT}/runs 2>&1")
    time.sleep(50)   # the last checkpoint: complete and copied
    stop.set()
    vol.commit()
    run = max((OUT / slug).glob("*/ckpt.pt"), key=lambda p: p.stat().st_mtime).parent
    return {"arm": arm, "run": str(run), "wall_s": round(time.time() - t0), "log": log.splitlines()[-12:]}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=20 * 60, cpu=4, memory=65536)
def evaluate(run, steps):
    vol.reload()
    run = Path(run)
    snaps = [run / f"ckpt-step{s}.pt" for s in steps if (run / f"ckpt-step{s}.pt").exists()]
    out = run / "eval"
    sh(f"python /opt/pilot/hagen_pilot.py {run} {out} " + " ".join(map(str, snaps)))
    vol.commit()
    return {p.name: p.read_bytes() for p in out.iterdir() if p.suffix in (".json", ".png")}


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=15 * 60, cpu=4, memory=32768)
def tbins(arm):
    out = FIRST[arm] / f"tbins-{arm}.json"
    sh(f"python /opt/pilot/hagen_tbins.py {FIRST[arm]} {FIRST[arm] / 'ckpt.pt'} {out}")
    return {out.name: out.read_bytes()}


def results(calls, dest):
    """Each call's result, or its error printed: one failure does not stop the others."""
    dest.mkdir(parents=True, exist_ok=True)
    done = []
    for c in calls:
        try:
            r = c.get()
        except Exception as e:
            print(f"call failed: {e!r}", flush=True)
            continue
        for name, data in (r.items() if all(isinstance(v, bytes) for v in r.values()) else ()):
            (dest / name).write_bytes(data)
        done.append(r)
    return done


@app.local_entrypoint()
def main(mode: str = "check"):
    try:
        vol.listdir("data/hagen/meta.json")
    except modal.exception.NotFoundError:
        with vol.batch_upload() as up:
            for f in ("clean.npy", "noisy.npy", "meta.json"):
                up.put_file(f"{DATA}/{f}", f"data/hagen/{f}")
    if mode == "check":
        calls = [tbins.spawn(a) for a in ARMS]
        tiny = train.spawn("A", "hagen-check-A", 20, 10)
        results(calls, HERE / "figures" / "hagen-pilot")
        runs = results([tiny], HERE / "figures" / "hagen-check")
        print(runs)
        results([evaluate.spawn(r["run"], (20,)) for r in runs], HERE / "figures" / "hagen-check")
    else:
        runs = results([train.spawn(a, f"hagen-pilot2-{a}", 20000, 5000) for a in ARMS], HERE / "figures" / "hagen-pilot")
        print(runs)
        results([evaluate.spawn(r["run"], (5000, 10000, 20000)) for r in runs], HERE / "figures" / "hagen-pilot")
