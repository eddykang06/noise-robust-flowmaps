#!/usr/bin/env bash
# Estimator robustness (brief, eddy 110e79f, step 1): sigma_robust.py, seven fits of the sigma
# estimator (D in {2, 8, 64}; 1k-50k clean points; uniform noise), each 20k steps, scored on the 50k
# noisy points. Sized from the quick-pass estimator inside 61495249 (job peak 1.14 GB).
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=01:30:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export NRFM_OUT=/n/scratch/users/e/edk005/nrfm
export OMP_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD
nvidia-smi --query-gpu=name --format=csv,noheader
echo "$(git rev-parse --short HEAD)"
python research/experiments/ambient-flowmap/sigma_robust.py
