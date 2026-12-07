#!/usr/bin/env bash
# W2S tile counts and background filter (w2s_tiles.py; lead, 2026-12-07): all 120 FOVs x 3 channels from the zip. CPU.
# Memory: one channel (400 frames, uint16, 0.2 GB) at a time plus the clean training averages; the comparable
# w2s_gain.py peaked at 1.3 GB (62038567): 3G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=01:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_tiles.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip \
  figures/micro-diag/w2s.json figures/micro-diag
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
