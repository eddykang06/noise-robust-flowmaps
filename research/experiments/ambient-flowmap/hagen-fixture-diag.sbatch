#!/usr/bin/env bash
# hagen_fixture_diag.py on the PR tree ($PR). CPU, small (20 fields of 512 px).
#   PR=<tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
python research/experiments/ambient-flowmap/hagen_fixture_diag.py $PR
