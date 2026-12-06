#!/usr/bin/env bash
# Bitwise single-GPU equivalence of train() between main 5c634b0 (pre-CIFAR) and a PR tree ($PR):
# configs/imf.yaml and configs/noise_robust_imf.yaml, seed 42, 300 steps (loss logged every 50, one
# evaluation and checkpoint at the end), both trees on this one GPU. Compares the logged losses and every
# tensor of the final checkpoint (net, ema, opt, sched, rng). Memory: toy runs peak at ~0.8 GB.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu,gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
BASE=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-5c634b0
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/parity/$SLURM_JOB_ID && mkdir -p $OUT
nvidia-smi --query-gpu=name --format=csv,noheader
for tree in $BASE $PR; do git -C $tree log -1 --oneline; done
for c in imf noise_robust_imf; do
  for side in base pr; do
    tree=$([ $side = base ] && echo $BASE || echo $PR)
    (cd $tree && python -m scripts.train --config configs/$c.yaml slug=parity seed=42 out_root=$OUT/$side/$c \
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
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
