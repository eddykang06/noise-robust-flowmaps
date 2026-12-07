#!/usr/bin/env bash
# W2S whole-field microscopy figure (w2s_fields.py; lead, 2026-12-07). CPU. Memory: the 76 FOVs' tile means from the
# mapped averages, plus one channel's frames (0.2 GB) at a time; comparable w2s_cut_sweep peaked at 0.5 GB: 2G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_fields.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip \
  /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/pilot figures/micro-diag/w2s-fields.png
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
