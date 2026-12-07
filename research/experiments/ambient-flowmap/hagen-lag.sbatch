#!/usr/bin/env bash
# Hagen 20x actin: correlated noise or rescale artefact? (hagen_lag.py; lead, 2026-12-07). CPU. Memory: two 2048^2
# pages at a time plus the averaged spectrum; the comparable diagnostics streamed pages at < 1.3 GB: 2G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python hagen_lag.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/candidates/hagen figures/candidates
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
