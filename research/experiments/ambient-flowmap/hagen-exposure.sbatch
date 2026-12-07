#!/usr/bin/env bash
# Hagen 20x actin: long vs short exposure distributions (hagen_exposure.py; lead, 2026-12-07). CPU. Memory: two 2048^2
# pages at a time plus 8x8-binned values (2 x 6M floats); hagen_lag peaked at 0.3 GB (62050141): 2G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python hagen_exposure.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/candidates/hagen figures/candidates
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
