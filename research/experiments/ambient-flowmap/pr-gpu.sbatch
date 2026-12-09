#!/usr/bin/env bash
# Full test suite of a PR tree ($PR) on a GPU node, so the CUDA-only tests run too.
# --mem: main since #24 peaks 7.13 GB in its CPU tests (62267361; the last GPU suite, 62072290, 2.05 GB before them): 11G. 1:30, verbose.
#   PR=<pr tree> [TESTS="<paths>"] DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu,gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=11G
#SBATCH --time=01:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
cd $PR && git log -1 --oneline
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
python -m pytest -v -rfEs --tb=short --durations=15 ${TESTS:-}
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
