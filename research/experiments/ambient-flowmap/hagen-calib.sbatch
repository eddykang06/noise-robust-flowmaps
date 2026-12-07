#!/usr/bin/env bash
# Hagen noisy-tile filter calibration and GAT floor (hagen_calib.py; lead 2026-12-07). Reads hagen_prep.py output.
# CPU. Memory: hagen_prep peaked at 12.1 GB (62073223); this holds clean, noisy and one smoothed set of images
# (about 4 GB) plus masks: 16G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
C=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/candidates
cd $HERE
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
$HOME/.conda/envs/nrfm/bin/python hagen_calib.py $C/hagen-prep figures/candidates/hagen-calib.json

sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
