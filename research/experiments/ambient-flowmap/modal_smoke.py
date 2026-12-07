"""CIFAR iMF smoke on Modal, 2 x H100 (human-approved Modal exception to the no-launch-wrapper rule; this branch only).
The repo tree at 84a203c (the CIFAR PR) is baked into the image; a Volume holds NRFM_DATA and NRFM_OUT.
`prepare` (CPU) fetches CIFAR-10 + split and the Inception network once; `smoke` (2 x H100, 1 h timeout) runs
ddp_check.py (ranks agree, losses finite), then torchrun scripts.train on configs/cifar10.yaml at 32 per GPU for
300 steps with a small end-of-run evaluation, sampling GPU memory every 2 s.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_smoke.py   (no app_create in env main)"""
import subprocess
import time
from pathlib import Path

import modal

TREE = "/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/cifar-cleanup"   # at 84a203c
COMMIT = "84a203c"
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "OMP_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}

app = modal.App("nrfm-cifar-smoke")
vol = modal.Volume.from_name("nrfm-cifar-smoke", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")   # training records git_state(); outside a checkout it records an empty commit
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=[".git", "**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "ddp_check.py", "/repo/ddp_check.py"))


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-c", f"set -o pipefail; {cmd}"], cwd="/repo", capture_output=True, text=True)
    print(out.stdout[-4000:], out.stderr[-4000:], flush=True)
    out.check_returncode()
    return out.stdout


@app.function(image=image, volumes={"/vol": vol}, timeout=3600, cpu=2)
def prepare():
    if not Path("/vol/data/cifar10/splits/clean0.10-seed42.json").exists():
        sh("python -m scripts.prepare_data cifar10")
    if not Path("/vol/data/weights/inception-2015-12-05.pt").exists():
        sh("python -m scripts.prepare_data inception")
    vol.commit()


@app.function(image=image, gpu="H100:2", volumes={"/vol": vol}, timeout=3600, cpu=8, memory=32768)
def smoke() -> dict:
    vol.reload()
    start = time.time()
    gpus = sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader")
    mon = subprocess.Popen("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > /tmp/mem.csv",
                           shell=True)
    check = sh("torchrun --standalone --nproc_per_node 2 ddp_check.py configs/cifar10.yaml train.batch_size=64")
    log = sh("torchrun --standalone --nproc_per_node 2 -m scripts.train --config configs/cifar10.yaml slug=smoke "
             "out_root=/vol/out runs_dir=/vol/out train.batch_size=64 train.steps=300 train.log_every=50 "
             "metric.n_samples=1000 2>&1 | while IFS= read -r l; do echo \"$(date +%s.%N) $l\"; done")
    mon.terminate()
    vol.commit()
    t = {int(w[2]): float(w[0]) for w in (l.split() for l in log.splitlines())
         if len(w) > 4 and w[1] == "step" and w[4] == "loss"}
    peak = {}
    for line in Path("/tmp/mem.csv").read_text().splitlines():
        g, m = line.split(", ")
        peak[g] = max(peak.get(g, 0), int(m))
    return {"commit": COMMIT, "gpus": gpus.strip(), "ddp_check": [l for l in check.splitlines() if "RESULT" in l],
            "s_per_step": (t[300] - t[100]) / 200 if 100 in t and 300 in t else None, "peak_mib": peak,
            "eval": [l for l in log.splitlines() if " step 300 " in l and " loss " not in l],
            "wall_s": round(time.time() - start, 1)}


@app.local_entrypoint()
def main():
    prepare.remote()
    print(smoke.remote())
