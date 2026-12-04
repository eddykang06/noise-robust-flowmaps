#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04): our 50k latents (61637492; official iMF-B/2, 1 step, omega 8, [0.4, 0.65]) decoded by
# our PyTorch decoder (within 1 level of iMF's, 61626337) to uint8 NCHW images for iMF's scorer (is-gap-score.sbatch).
# Memory: streamed into a memory-mapped .npy, one 1000-image chunk on the host (16G OOM'd when it was held whole).
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:15:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
OURS=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-isgap
SRC=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/imf-src
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
W=$DATA/weights/imf
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap/$SLURM_JOB_ID && mkdir -p $OUT
NRFM=$HOME/.conda/envs/nrfm/bin/python
JAX=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-gpu/bin/python
export NRFM_DATA=$DATA NRFM_OUT=$OUT WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false
CKPT=$W/iMF-B-2-flax/iMF-B-2   # the orbax checkpoint itself: its parent has no checkpoint_* dirs, and flax
                               # would silently return the untouched target
nvidia-smi --query-gpu=name --format=csv,noheader
echo "ours $(git -C $OURS log -1 --oneline); iMF $(git -C $SRC log -1 --format=%h); Flax checkpoint $CKPT"
mkdir -p $(dirname /n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap-score/ours-40ef0cffdb13.npy)
cd $OURS && PYTHONPATH=$OURS $NRFM $HERE/imf_ours.py decode /n/scratch/users/e/edk005/nrfm/ambient-flowmap/imf-parity/61637492/run/final_eval/40ef0cffdb13.pt /n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap-score/ours-40ef0cffdb13.npy
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
