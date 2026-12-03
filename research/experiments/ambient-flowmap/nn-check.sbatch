#!/usr/bin/env bash
# nn-similarity PR (brief, model-agnostic, 2026-12-03): GPU check of the DINOv2 features (nn_gpu_check.py),
# then the script end to end: ADM's released 50k guided samples against ImageNet val (streamed, 50k).
# Memory is an estimate: the 9.8 GB sample batch plus one decoded shard.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-nn}
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/nn-check/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=$DATA OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PR
PY=$HOME/.conda/envs/nrfm/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
$PY $HERE/nn_gpu_check.py
start=$(date +%s)
$PY -m scripts.nn_similarity --samples $DATA/adm/admnet_guided_upsampled_imagenet256.npz --reference imagenet:val \
  --features dinov2 --out $OUT
echo "end to end: $(( $(date +%s) - start )) s"
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
