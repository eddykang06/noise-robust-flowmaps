#!/usr/bin/env bash
# Final-eval PR (brief, 2026-12-03), decoding parity (bar 2): 64 fixed latents decoded by our path
# (torch SD-VAE ft-MSE, GPU and CPU) and by iMF's (Flax SD-VAE, CPU JAX); pixel differences.
# Memory is an estimate (two VAEs, 64 images).
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-eval}
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/decode-parity/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=$DATA OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PR
cd $PR && echo "PR $(git log -1 --oneline)"
$HOME/.conda/envs/nrfm/bin/python $HERE/decode_parity.py ours $OUT
JAX_PLATFORMS=cpu /n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-jax/bin/python $HERE/decode_imf.py $OUT $DATA/weights
$HOME/.conda/envs/nrfm/bin/python $HERE/decode_parity.py compare $OUT
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
