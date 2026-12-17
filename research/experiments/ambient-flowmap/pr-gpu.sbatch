#!/usr/bin/env bash
# Full test suite of a PR tree ($PR) on a GPU node, so the CUDA-only tests run too.
# --mem: 16G, the size the full suite ran in on Modal (12-10; no O2 peak measured for it since #29/#30). Time 2:30: the
# suite's tests sum to about 63 min on an L4 (suite-durations.json, 12-10). Verbose.
#   PR=<pr tree> [TESTS="<paths>"] DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu,gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
cd $PR && git log -1 --oneline
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
python -m pytest -v -rfEs --tb=short --durations=15 ${TESTS:-}
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
