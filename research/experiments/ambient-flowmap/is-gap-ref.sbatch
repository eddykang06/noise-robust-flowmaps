#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04; ours stays PyTorch, iMF's JAX only in the imf-gpu env, cuDNN 9.1.1.17):
# official iMF-B/2, 1 step, omega 8, [0.4, 0.65]. Sampler parity passed (61772447: rel. L2 2.8e-6). Here: iMF's own just_evaluate, unmodified (their FID/IS on their samples), then our scorer on the images it scored.
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=04:00:00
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
cd $SRC && PYTHONPATH=$SRC $JAX $HERE/imf_reference.py official $CKPT $W/imagenet_256_fid_stats.npz $OUT 2>&1 | grep -iE 'fid|inception|best|omega|restor|error|Traceback' | tail -20
cd $OURS && PYTHONPATH=$OURS $NRFM $HERE/imf_ours.py score $OUT/imf_images.npz
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
