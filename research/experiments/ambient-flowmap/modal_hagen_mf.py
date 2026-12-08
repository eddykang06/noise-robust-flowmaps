"""Hagen learnability pilot, MeanFlow vs iMF, both with adaptive weighting (brief 2026-12-08; human: Modal 1 x H100
per arm, cap $10 per arm). Same setting for both, only the objective differs:
- 2 x 2-averaged 256 tiles of all 80 train fields, clean;
- imfDiT-B/16 with u-prediction and gates at 0 (official);
- seed 42, 20k steps at batch 32, EMA 0.999;
- scored with EMA and online weights every 5k steps (FID vs 2000 test tiles at 1 and 2 steps, attn_scale, grids).
Objectives:
- MeanFlow at its ImageNet settings: logit-normal(-0.4, 1) for t and r, r != t for 25%, norm_p 1, eps 1e-3.
- iMF: the config's noise_robust_imf (exactly iMF on clean data) with norm_p 1.
Tree: a clone of claude/hagen-meanflow with .git. Bound from the timeout: 115 min x $4.6/h = $8.8 per arm.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_hagen_mf.py"""
import os
import subprocess
import sys
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-mf-tree"   # claude/hagen-meanflow
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
COMMON = ["seed=42", "data.clean_frac=1.0", "data.average=2", "model.input_size=256", "model.patch_size=16",
          "model.prediction=u", "train.steps=20000", "train.batch_size=32", "train.eval_every=5000",
          "train.log_every=500", "train.ema=0.999", "metric.n_samples=2000", "sampler.steps=[1, 2]"]
ARMS = {"meanflow": ["objective={name: meanflow, P_mean_t: -0.4, P_std_t: 1.0, P_mean_r: -0.4, P_std_r: 1.0, "
                     "ratio: 0.25, norm_p: 1.0, norm_eps: 0.001, t_margin: 0.05, guidance: false}"],
        "imf": ["objective.norm_p=1.0"]}

app = modal.App("nrfm-hagen-mf")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "pilot_scores.py", "/opt/pilot/pilot_scores.py"))


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=115 * 60, cpu=4, memory=49152)
def arm(name):
    os.chdir("/repo")
    print(subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_meanflow.py"], capture_output=True,
                         text=True).stdout[-400:], flush=True)
    sys.path.insert(0, "/opt/pilot")
    from pilot_scores import main as scored
    for _ in scored("configs/hagen.yaml", Path(f"/vol/out/hagen-mf/{name}"), [f"slug=hagen-mf-{name}", *COMMON, *ARMS[name]]):
        vol.commit()
    vol.commit()


@app.local_entrypoint()
def main():
    for name, call in [(n, arm.spawn(n)) for n in ARMS]:
        try:
            call.get()
            print(f"{name}: done", flush=True)
        except Exception as e:
            print(f"{name} failed: {e!r}", flush=True)
