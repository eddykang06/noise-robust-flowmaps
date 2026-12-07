#!/usr/bin/env bash
# Bitwise single-GPU equivalence of train() between a base tree ($BASE_TREE, default main 5c634b0) and a PR tree ($PR):
# configs/imf.yaml and configs/noise_robust_imf.yaml, seed 42, 300 steps (loss logged every 50, one
# evaluation and checkpoint at the end), both trees on this one GPU. Compares the logged losses and every
# tensor of the final checkpoint (net, ema, opt, sched, rng). Then the PR tree loads the base's run directory
# (load_run) and a labels file written by the base's estimate_sigma (build_dataset with data.sigma_hat).
# Each tree runs with its own src on PYTHONPATH (flat src/ or src/nrfm/). Memory: toy runs peak at ~1.1 GB.
#   PR=<pr tree> [BASE_TREE=<base tree>] DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu,gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
BASE=${BASE_TREE:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-5c634b0}   # not $BASE: the submit environment sets it (the base branch)
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/parity/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_OUT=$OUT   # configs read it (estimate_sigma); the trainings set out_root
nvidia-smi --query-gpu=name --format=csv,noheader
for tree in $BASE $PR; do git -C $tree log -1 --oneline; done
for c in imf noise_robust_imf; do
  for side in base pr; do
    tree=$([ $side = base ] && echo $BASE || echo $PR)
    (cd $tree && PYTHONPATH=$tree/src:$tree python -m scripts.train --config configs/$c.yaml slug=parity seed=42 out_root=$OUT/$side/$c \
       runs_dir=$OUT/$side/$c train.steps=300 train.log_every=50 train.eval_every=300) > $OUT/$side-$c.log 2>&1
  done
  python - $OUT $c <<'PY'
import sys, glob, re
import torch
out, c = sys.argv[1:]
loss = lambda side: [re.sub(r" \d+s loss", " loss", l.strip()) for l in open(f"{out}/{side}-{c}.log") if l.startswith("step")]
lb, lp = loss("base"), loss("pr")
ck = [torch.load(glob.glob(f"{out}/{s}/{c}/parity/*/ckpt.pt")[0], map_location="cpu", weights_only=False) for s in ("base", "pr")]
def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) == type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
keys = {k: same(ck[0][k], ck[1][k]) for k in ck[0] if k != "elapsed"}
print(f"RESULT {c}: {len(lb)} log lines, losses equal {lb == lp}; ckpt keys equal {ck[0].keys() == ck[1].keys()}; "
      + " ".join(f"{k} {v}" for k, v in keys.items()))
if lb != lp:
    print("\n".join(f"  base {a}\n  pr   {b}" for a, b in zip(lb, lp) if a != b))
PY
done
C="corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"
(cd $BASE && PYTHONPATH=$BASE/src:$BASE python -m scripts.estimate_sigma $OUT/labels.pt --config configs/noise_robust_imf.yaml \
   slug=parity seed=42 "$C" sigma_estimator.max_steps=50 sigma_estimator.min_steps=0 sigma_estimator.eval_every=50) > $OUT/labels.log 2>&1
(cd $PR && PYTHONPATH=$PR/src:$PR python - $OUT "$C" <<'PY'
import glob, sys
from pathlib import Path
from nrfm.config import load
from nrfm.training import build_dataset, load_run
out, c = sys.argv[1:]
run = Path(glob.glob(f"{out}/base/noise_robust_imf/parity/*/ckpt.pt")[0]).parent
cfg, net, step = load_run(run)
data = build_dataset(load("configs/noise_robust_imf.yaml", ["slug=parity", "seed=42", c, f"data.sigma_hat={out}/labels.pt"]))
print(f"RESULT old artifacts: run {run.name} loads at step {step} ({sum(p.numel() for p in net.parameters())} params); "
      f"labels file feeds build_dataset: {len(data)} samples, {int((data.sigma > 0).sum())} with estimated sigma")
PY
)
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
