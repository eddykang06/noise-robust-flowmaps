"""MeanFlow U-Net learnability check on Hagen (brief 2026-12-08; human: Modal 1 x H100, cap $25).
configs/hagen.yaml as on its PR branch (mf_unet_hagen256, noise_robust_mf with MF's recipe, 2 x 2-averaged 256 tiles,
train.dihedral). Here: all 80 train fields clean, seed 42, batch 64, EMA 0.999 (MF's 0.9999 lags in short runs) and the
online weights scored every 5k (pilot_scores.py: FID vs 2000 test tiles at 1 and 2 steps, sample grids under test tiles,
a training-tile grid). Tree: a clone of the PR branch with .git.
`--mode time`: 300 steps (scored at 300 only), for the step time over steps 100-300.
`--mode check`: STEPS steps.
    ~/.local/bin/modal run -e Noise-Robust-Flow-Maps research/experiments/ambient-flowmap/modal_hagen_unet.py --mode time"""
import os
import sys
from pathlib import Path

import modal

TREE = "/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-unet-tree"   # claude/nn-tiles
HERE = Path(__file__).parent
ENV = {"NRFM_DATA": "/vol/data", "NRFM_OUT": "/vol/out", "PYTHONPATH": "/repo/src:/repo", "OMP_NUM_THREADS": "4",
       "PYTHONUNBUFFERED": "1"}
COMMON = ["seed=42", "data.clean_frac=1.0", "train.batch_size=64", "train.ema=0.999", "metric.n_samples=2000",
          "sampler.steps=[1, 2]"]
STEPS = 20000   # 0.765 s/step measured at batch 64: 30k (6.4 h, ~$29) exceeds the $25 cap; 20k is ~$21

app = modal.App("nrfm-hagen-unet")
vol = modal.Volume.from_name("nrfm-w2s-pilot")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git")
         .run_commands("git config --global --add safe.directory '*'")
         .pip_install_from_requirements(f"{TREE}/requirements.txt")
         .env(ENV)
         .add_local_dir(TREE, "/repo", ignore=["**/__pycache__", "**/*.pyc"])
         .add_local_file(HERE / "pilot_scores.py", "/opt/pilot/pilot_scores.py"))


@app.function(image=image, gpu="H100", volumes={"/vol": vol}, timeout=5 * 3600, cpu=8, memory=65536)   # bound $23 at ~$4.6/h (cap $25)
def run(name, steps, every):
    os.chdir("/repo")
    sys.path.insert(0, "/opt/pilot")
    from pilot_scores import main as scored
    for _ in scored("configs/hagen.yaml", Path(f"/vol/out/hagen-unet/{name}"),
                    [f"slug=hagen-unet-{name}", *COMMON, f"train.steps={steps}", f"train.eval_every={every}",
                     f"train.log_every={min(100, every)}"]):
        vol.commit()
    vol.commit()


@app.local_entrypoint()
def main(mode: str = "time"):
    run.remote(*(("time", 300, 300) if mode == "time" else ("check", STEPS, 5000)))
