"""Hagen four-run sweep on Modal (brief 2026-12-09; human: Modal cap $275 for the whole sweep). Containers: 1 x H100 with
4 CPUs and 32 GB (the measured ~$4.6/h size).
`--mode timing`: data_timing.py on configs/hagen.yaml as run 3 trains (8 clean + 72 noisy fields, batch 64): real,
compute-only and data-wait seconds per step, and GPU utilization (sweep step 1). Bound: 30 min, about $2.3.
`--mode compile`: step 2b, train.compile true vs step (equivalence over 50 steps, time over steps 100-400), ~25 min.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_sweep.py --mode timing"""
import os
import subprocess
import sys
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/sweep-tree"   # claude/hagen-sweep (the timing ran on main fab3050)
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


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=45 * 60, cpu=4, memory=32768)
def compile_check():
    """Step 2b: train.compile true (the loss) vs step (the whole step) through scripts.train, run 3's data, seed 42.
    Equivalence: 50 steps logged every step, `true` twice (its run-to-run spread) and `step` once. Timing: 400 steps
    logged every 100, one run per mode (seconds per step over steps 100-400)."""
    os.chdir("/repo")
    common = ["seed=42", "metric.n_samples=64", "sampler.steps=[1]", "out_root=/tmp/compile", "runs_dir=/tmp/compile/runs"]
    logs = {}
    for name, extra in [("true-a", ["train.compile=true", "train.steps=50", "train.log_every=1", "train.eval_every=50"]),
                        ("true-b", ["train.compile=true", "train.steps=50", "train.log_every=1", "train.eval_every=50"]),
                        ("step-a", ["train.compile=step", "train.steps=50", "train.log_every=1", "train.eval_every=50"]),
                        ("true-time", ["train.compile=true", "train.steps=400", "train.log_every=100", "train.eval_every=400"]),
                        ("step-time", ["train.compile=step", "train.steps=400", "train.log_every=100", "train.eval_every=400"])]:
        out = subprocess.run([sys.executable, "-m", "scripts.train", "--config", "configs/hagen.yaml", f"slug=compile-{name}",
                              *common, *extra], capture_output=True, text=True)
        logs[name] = [l for l in out.stdout.splitlines() if l.startswith("step ") and " loss " in l]
        print(name, out.returncode, logs[name][-1] if logs[name] else out.stderr[-2000:], flush=True)
    return logs


@app.local_entrypoint()
def main(mode: str = "timing"):
    if mode == "timing":
        timing.remote(["train.batch_size=64"])
    if mode == "compile":
        import json
        logs = compile_check.remote()
        loss = lambda name: [float(l.split(" loss ")[1].split()[0]) for l in logs[name]]
        secs = lambda name: {int(l.split()[1]): float(l.split()[2].rstrip("s")) for l in logs[name]}
        a, b, c = loss("true-a"), loss("true-b"), loss("step-a")
        spread = max(abs(x - y) / abs(x) for x, y in zip(a, b))
        diff = max(abs(x - y) / abs(x) for x, y in zip(a, c))
        rate = lambda name: (secs(name)[400] - secs(name)[100]) / 300
        print(json.dumps({"loss_rel_spread_true_vs_true": spread, "loss_rel_diff_true_vs_step": diff,
                          "s_per_step_true": round(rate("true-time"), 4), "s_per_step_step": round(rate("step-time"), 4),
                          "steps_compared": len(a)}), flush=True)
