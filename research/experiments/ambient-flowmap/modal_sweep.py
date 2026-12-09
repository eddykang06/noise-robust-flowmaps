"""Hagen four-run sweep on Modal (brief 2026-12-09; human: Modal cap $275 for the whole sweep). Containers: 1 x H100 with
4 CPUs and 32 GB (the measured ~$4.6/h size).
`--mode timing`: data_timing.py on configs/hagen.yaml as run 3 trains (8 clean + 72 noisy fields, batch 64): real,
compute-only and data-wait seconds per step, and GPU utilization (sweep step 1). Bound: 30 min, about $2.3.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_sweep.py --mode timing"""
import os
import subprocess
import sys
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-tree"   # main (fab3050 for the timing)
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}

app = modal.App("nrfm-sweep")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "data_timing.py", "/opt/sweep/data_timing.py"))


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=30 * 60, cpu=4, memory=32768)
def timing(overrides: list[str]):
    os.chdir("/repo")
    subprocess.run([sys.executable, "/opt/sweep/data_timing.py", "configs/hagen.yaml", "slug=timing", *overrides], check=True)


@app.local_entrypoint()
def main(mode: str = "timing"):
    if mode == "timing":
        timing.remote(["train.batch_size=64"])
