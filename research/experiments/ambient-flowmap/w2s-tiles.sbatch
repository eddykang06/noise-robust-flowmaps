#!/usr/bin/env bash
# W2S tiles, background filter (mode + 3 robust std) and the pilot's averages (w2s_tiles.py; lead, 2026-12-07): 120 FOVs x 3 channels. CPU.
# Memory: averages (0.4 GB) + noisy block images (0.9 GB) + one channel's frames (0.2 GB); the noise-tolerance version
# peaked at 0.65 GB (62040787): 4G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_tiles.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip \
  figures/micro-diag /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/pilot
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
