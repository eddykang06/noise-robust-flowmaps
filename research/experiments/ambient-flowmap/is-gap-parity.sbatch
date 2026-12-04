#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04), part 1: sampler parity. iMF's own one-step sample (their JAX code, imf-gpu env,
# official Flax checkpoint, restore asserted) vs ours (src/sampling.imf, imported .pth) on the same noise and labels,
# omega 8, [0.4, 0.65]; iMF side on CPU (fp32 reference; jaxlib 0.4.30 failed with pip cuDNN 9.28 on a V100).
# Short, separate from the scorer swaps (is-gap-ref.sbatch). Memory an estimate.
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
OURS=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-isgap
SRC=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/imf-src
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
W=$DATA/weights/imf
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap-parity/$SLURM_JOB_ID && mkdir -p $OUT
NRFM=$HOME/.conda/envs/nrfm/bin/python
JAX=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-gpu/bin/python
export NRFM_DATA=$DATA NRFM_OUT=$OUT WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false
CKPT=$W/iMF-B-2-flax/iMF-B-2   # the orbax checkpoint itself: its parent has no checkpoint_* dirs, and flax
                               # would silently return the untouched target
nvidia-smi --query-gpu=name --format=csv,noheader
echo "ours $(git -C $OURS log -1 --oneline); iMF $(git -C $SRC log -1 --format=%h); Flax checkpoint $CKPT"
cd $OURS && $NRFM -m scripts.import_imf $W/iMF-B-2.pth $OUT/run runs_dir=$OUT
cd $SRC && JAX_PLATFORMS=cpu PYTHONPATH=$SRC $JAX $HERE/imf_reference.py parity $CKPT $OUT/parity.npz
cd $OURS && PYTHONPATH=$OURS $NRFM $HERE/imf_ours.py parity $OUT/parity.npz $OUT/run
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
