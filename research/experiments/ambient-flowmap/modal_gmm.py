"""Loss weighting on the GMM toy (brief, 2026-12-07; human-approved: Modal, one L4 per run, cap $35; env
Noise-Robust-Flow-Maps). scripts.train on configs/gmm.yaml from a standalone clone of claude/loss-weighting (TREE, with
its .git, so records carry the commit); 100k steps, batch 1024, evaluations at every 20k (the config's budget).
Arms: 1 norm_p 0; 2 norm_p 1 (the human's diagnostic exception); 3 inverse-variance weighting; clean controls of 1
and 2. Seeds 42, 43, 44. Each run is its own guarded call and writes its records to its own file on the volume; the
entrypoint appends them to research/runs/ambient-flowmap.jsonl.
`--mode pilot`: arm 3, seed 42, 2000 steps (evaluations at 1000), to time a step on the L4; and the PR's GMM tests on
the L4 (the O2 GPU queue is days out).
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_gmm.py --mode pilot"""
import subprocess
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/gmm-tree"   # claude/loss-weighting 06188ba
OUT = Path("/vol/out/gmm")
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
CLEAN = "corruption.clean_frac=1.0"
ARMS = {"plain": [], "adaptive": ["objective.norm_p=1.0"], "inverse_variance": ["objective.weighting=inverse_variance"],
        "plain-clean": [CLEAN], "adaptive-clean": ["objective.norm_p=1.0", CLEAN]}
SEEDS = (42, 43, 44)
TIMEOUT_MIN = 125   # measured 0.06 s/step + ~45 s per evaluation: ~105 min per run; bound 15 x 125/60 h x $1.08 = $33.8

app = modal.App("nrfm-gmm-weighting")
vol = modal.Volume.from_name("nrfm-gmm", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"]))


@app.function(image=image, gpu="L4", volumes={"/vol": vol}, timeout=TIMEOUT_MIN * 60, cpu=4, memory=16384)
def train(arm, seed, steps, every):
    runs = OUT / "runs" / f"{arm}-s{seed}-{steps}"
    out = subprocess.run(
        ["python", "-m", "scripts.train", "--config", "configs/gmm.yaml", "slug=ambient-flowmap", f"seed={seed}",
         *ARMS[arm], f"train.steps={steps}", f"train.eval_every={every}", f"train.log_every={min(1000, every)}",
         f"out_root={OUT}", f"runs_dir={runs}"], cwd="/repo", capture_output=True, text=True)
    print(out.stdout[-4000:], out.stderr[-3000:], flush=True)
    vol.commit()
    out.check_returncode()
    return (runs / "ambient-flowmap.jsonl").read_text(), [l for l in out.stdout.splitlines() if l.startswith("step ")][-3:]


@app.function(image=image, gpu="L4", timeout=20 * 60, cpu=4, memory=16384)
def tests():
    out = subprocess.run(["python", "-m", "pytest", "-q", "-rs", "tests/test_gmm_weighting.py"], cwd="/repo",
                         capture_output=True, text=True)
    return out.stdout[-3000:]


@app.local_entrypoint()
def main(mode: str = "pilot"):
    jobs = [("inverse_variance", 42, 2000, 1000)] if mode == "pilot" else [(a, s, 100000, 20000) for a in ARMS for s in SEEDS]
    calls = [(j, train.spawn(*j)) for j in jobs]
    checks = tests.spawn() if mode == "pilot" else None
    for j, c in calls:
        try:
            records, tail = c.get()
        except Exception as e:
            print(f"{j} failed: {e!r}", flush=True)
            continue
        print(j, *tail, sep="\n  ", flush=True)
        if mode != "pilot":   # the direction's runs file (local paths only here: the container imports this module)
            with (Path(__file__).parents[2] / "runs" / "ambient-flowmap.jsonl").open("a") as f:
                f.write(records)
        else:
            print(records, flush=True)
    if checks:
        print(checks.get(), flush=True)
