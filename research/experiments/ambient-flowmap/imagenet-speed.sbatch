#!/usr/bin/env bash
# Training throughput of main's full iMF-B/2 ImageNet config on one A100 80GB, to cost a full
# 240-epoch run: 400 steps each of fp32 batch 32 (the config), bf16 batch 32 and bf16 batch 128,
# on 50,000 training latents with Gaussian noise, every log line timestamped. Seconds per step
# come from the log lines between steps 100 and 400 (warm-up and the final evaluation excluded).
# Memory: 1.5x-plus the 2,048-image check 60846467 (1.54 GB), scaled for the 50,000-image cache.
#SBATCH --partition=gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data NRFM_OUT=/n/scratch/users/e/edk005/nrfm
OUT=$NRFM_OUT/imagenet-speed/$SLURM_JOB_ID && mkdir -p $OUT
cd /n/scratch/users/e/edk005/nrfm/main-parquet && git log -1 --oneline && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run() {  # run <name> <precision> <batch>
  echo "== $1"
  python -u -m scripts.train --config configs/imagenet.yaml slug=$1 out_root=$OUT/$1 runs_dir=$OUT \
    data.n=50000 "corruption={name: gaussian, sigma: 0.5, clean_frac: 0.5}" \
    train.precision=$2 train.batch_size=$3 train.steps=400 train.log_every=50 train.eval_every=100000 \
    metric.n_samples=1000 sampler.batch=250 "sampler.steps=[1]" 2>&1 \
    | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done
}

for spec in "fp32-b32 fp32 32" "bf16-b32 bf16 32" "bf16-b128 bf16 128"; do
  set -- $spec
  run $1 $2 $3 > $OUT/$1.log || echo "$1 failed (see $OUT/$1.log)"
  awk -v n=$1 -v b=$3 '$2=="step" && $3==100 {t0=$1} $2=="step" && $3==400 {s=($1-t0)/300;
    printf "RESULT %s: %.3f s/step, %.0f img/s, 240 epochs = %.1f days\n", n, s, b/s, 1281167*240/(b/s)/86400}' $OUT/$1.log
  grep -m1 -i 'out of memory' $OUT/$1.log || true
done
