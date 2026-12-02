#!/usr/bin/env bash
# Redraws figures/sigma-quick-samples.png from the saved plane samples (no GPU, no sampling).
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
D=research/experiments/ambient-flowmap
PYTHONPATH=$PWD/$D python -c "from pathlib import Path; from figures import fig_sigma_quick; fig_sigma_quick(Path('$D/figures'))"
ls -l $D/figures/sigma-quick-samples.png
