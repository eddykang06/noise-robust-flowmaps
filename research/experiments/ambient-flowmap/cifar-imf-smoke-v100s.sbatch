#!/usr/bin/env bash
# V100S variant (no TF32; start estimates 2026-12-06). GPU smoke of configs/cifar10.yaml on the multi-GPU path: torchrun on 2 GPUs, 32 per GPU (the 8 x 32
# layout's per-GPU load), 300 steps, then the end-of-run evaluation (FID on 1,000 samples). Reports
# s/step (log lines between steps 100 and 300; 32 GB cards: PER_GPU=16 if 32 OOMs), peak memory per GPU (nvidia-smi every 2 s) and the GPU type.
# Host memory an estimate: two ranks, each with the 50k images (0.6 GB) and the corrupted cache mapped.
#   PR=<tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:teslaV100s:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=4
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data NRFM_OUT=/n/scratch/users/e/edk005/nrfm
OUT=$NRFM_OUT/ambient-flowmap/cifar-imf-smoke/$SLURM_JOB_ID && mkdir -p $OUT
cd $PR && git log -1 --oneline
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > $OUT/mem.csv &
MON=$!
python -m torch.distributed.run --standalone --nproc_per_node=2 -m scripts.train --config configs/cifar10.yaml \
  slug=cifar10-imf-smoke out_root=$OUT runs_dir=$OUT train.batch_size=$((2 * ${PER_GPU:-32})) train.steps=300 train.log_every=50 \
  metric.n_samples=1000 2>&1 | while IFS= read -r l; do echo "$(date +%s.%N) $l"; done | tee $OUT/train.log
kill $MON
awk '$2=="step" && $3==100 {t0=$1} $2=="step" && $3==300 && $5=="loss" {printf "RESULT %.3f s/step (2 GPUs x 32)\n", ($1-t0)/200}' $OUT/train.log
awk -F', ' '{m[$1] = ($2 > m[$1]) ? $2 : m[$1]} END {for (g in m) printf "RESULT GPU %s peak %d MiB\n", g, m[g]}' $OUT/mem.csv
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
