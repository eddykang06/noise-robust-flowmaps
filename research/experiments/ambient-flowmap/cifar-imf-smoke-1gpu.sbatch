#!/usr/bin/env bash
# 1-GPU smoke of configs/cifar10.yaml (lead, 2026-12-06: numbers now, while the 2-GPU check waits): 32 images per
# step (the 8 x 32 layout's per-GPU load), 300 steps, then the end-of-run evaluation (FID on 1,000 samples, steps
# 1/2/4/8). Any gpu_quad card (soonest start); reports the card, s/step (log lines between steps 100 and 300) and
# peak GPU memory (nvidia-smi every 2 s). Host memory an estimate: the 50k images (0.6 GB) and the stored
# corruption mapped, one process.
#   PR=<tree> [PER_GPU=16] DESC=... interns/bin/submit <this>   (32 OOMs on 32 GB V100S: 62030775)
#SBATCH --partition=gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data NRFM_OUT=/n/scratch/users/e/edk005/nrfm
OUT=$NRFM_OUT/ambient-flowmap/cifar-imf-smoke/$SLURM_JOB_ID && mkdir -p $OUT
cd $PR && git log -1 --oneline
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > $OUT/mem.csv &
MON=$!
python -m scripts.train --config configs/cifar10.yaml slug=cifar10-imf-smoke-1gpu out_root=$OUT runs_dir=$OUT \
  train.batch_size=${PER_GPU:-32} train.steps=300 train.log_every=50 metric.n_samples=1000 2>&1 \
  | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done | tee $OUT/train.log
kill $MON
awk '$2=="step" && $3==100 {t0=$1} $2=="step" && $3==300 && $5=="loss" {printf "RESULT %.3f s/step (1 GPU x %s)\n", ($1-t0)/200, b}' b=${PER_GPU:-32} $OUT/train.log
awk -F', ' '{m[$1] = ($2 > m[$1]) ? $2 : m[$1]} END {for (g in m) printf "RESULT GPU %s peak %d MiB\n", g, m[g]}' $OUT/mem.csv
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
