#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04): iMF's own scorer (utils/fid_util: jax_fid Inception, their FID statistics and
# Inception score) on our decoded 50k (is-gap-decode.sbatch), JAX on CPU (their GPU JAX fails on these nodes' cuDNN,
# 61772744). Sampler parity passed (61772447). compute_stats is replicated without its multihost gather, which
# fails on a CPU backend (61778498, after 50 min). Memory: 61778498 peaked at 23.9 GB with extra copies; now none.
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
SRC=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/imf-src
W=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/weights/imf
JAX=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-gpu/bin/python
export WANDB_MODE=disabled JAX_PLATFORMS=cpu
cd $SRC && echo "iMF $(git log -1 --format=%h)"
PYTHONPATH=$SRC $JAX $HERE/imf_reference.py score_images /n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap-score/ours-40ef0cffdb13.npy $W/imagenet_256_fid_stats.npz
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
