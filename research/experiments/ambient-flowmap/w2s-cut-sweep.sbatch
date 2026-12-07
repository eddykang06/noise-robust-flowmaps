#!/usr/bin/env bash
# W2S background-cut sweep (w2s_cut_sweep.py; lead, 2026-12-07): c in {1,2,3,5,8}, tile mean and tile p95. CPU.
# Reads the averages from w2s_tiles.py and the k = 1 frames of the 68 noisy FOVs from the zip. Memory: one channel
# (0.2 GB) + the k = 1 images (0.2 GB) + mapped averages; w2s_tiles peaked at 1.6 GB (62041162): 3G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=01:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_cut_sweep.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip \
  /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/pilot figures/micro-diag
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
