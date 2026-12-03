#!/usr/bin/env bash
# CPU tests of the sigma-estimator hardening PR (branch sigma-harden, worktree $PR): the whole
# non-GPU pytest suite (brief, eddy, "verify and harden": CPU tests first).
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-harden}
cd $PR && echo "$(git log -1 --oneline)"
python -m pytest -q -rs
