#!/usr/bin/env bash
# Final-eval PR (brief, 2026-12-03): robustness (bar 4) and check 3 (spiral and MNIST end to end);
# see robustness.py. Memory is an estimate (MNIST on the device, ADM's 2 GB reference batch).
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-eval}
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/robustness/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data NRFM_OUT=$OUT OMP_NUM_THREADS=1 PYTHONPATH=$PR
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
$HOME/.conda/envs/nrfm/bin/python $HERE/robustness.py $OUT
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
