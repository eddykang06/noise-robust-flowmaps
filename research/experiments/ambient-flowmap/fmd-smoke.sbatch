#!/usr/bin/env bash
# FMD PR GPU smoke (brief, 2026-12-03): ambient iMF on configs/fmd.yaml (placeholder data options),
# 300 updates at batch 8, evaluated once at 300 (FID placeholder on the 48 validation tiles), figure.
# Memory is an estimate: the pooled training tiles (~2.4 GB float32) plus model.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-fmd}
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/fmd-smoke/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data NRFM_OUT=$OUT OMP_NUM_THREADS=1
PY=$HOME/.conda/envs/nrfm/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
$PY -c "
from src.config import load; from src.training import build_dataset
cfg = load('configs/fmd.yaml', ['slug=fmd-smoke'])
d = build_dataset(cfg)
noisy = d.sigma > 0
print('training set', tuple(d.x.shape), 'clean', int((~noisy).sum()), 'noisy', int(noisy.sum()),
      'sigma per setup', [round(float(d.sigma[(d.cond == c) & noisy][0]), 4) for c in range(3)],
      'x mean/std clean', round(float(d.x[~noisy].mean()), 3), round(float(d.x[~noisy].std()), 3))"
$PY -m scripts.train --config configs/fmd.yaml slug=fmd-smoke runs_dir=$OUT train.steps=300 train.eval_every=300 \
  train.log_every=50 train.batch_size=8 sampler.batch=48
ls $OUT/fmd-smoke/*/
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
