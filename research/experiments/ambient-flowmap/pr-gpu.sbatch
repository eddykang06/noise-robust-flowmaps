#!/usr/bin/env bash
# Full test suite of a PR tree ($PR) on a GPU node, so the CUDA-only tests run too.
# --mem: CPU suite peak 4.4 GB (62012400); GPU suite peak 1.7 GB, hit 30 min at ~85% (62014644): 1:30, verbose.
#   PR=<pr tree> [TESTS="<paths>"] DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu,gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=7G
#SBATCH --time=01:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
cd $PR && git log -1 --oneline
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
python -m pytest -v -rfEs --tb=short --durations=15 ${TESTS:-}
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
