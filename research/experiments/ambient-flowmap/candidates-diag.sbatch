#!/usr/bin/env bash
# Diagnostics of the W2S replacement candidates (candidates_diag.py; lead, 2026-12-07): Hagen 2021 20x (GigaDB 04) and
# EMDiffuse brain. CPU. Memory an estimate: Hagen's 200 clean 2048^2 float32 pages (3.4 GB) + the two-stain composites
# (3.4 GB) + working copies; measured peak 7.0 GB (62047409): 11G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=11G
#SBATCH --time=03:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$HOME/.conda/envs/nrfm/bin/python candidates_diag.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/candidates figures/candidates ${WHICH:-}
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
