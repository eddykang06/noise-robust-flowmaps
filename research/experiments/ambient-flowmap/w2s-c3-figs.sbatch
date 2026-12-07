#!/usr/bin/env bash
# W2S c = 3 cut examples (w2s_c3_figs.py; lead, 2026-12-07). CPU.
# Reads the averages from w2s_tiles.py and the k = 1 frames of the 68 noisy FOVs from the zip. Memory: one channel
# (0.2 GB), the k = 1 images (0.2 GB) and all stride-32 tiles of both (1.6 GB): 6G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_c3_figs.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip \
  /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/pilot figures/micro-diag
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
