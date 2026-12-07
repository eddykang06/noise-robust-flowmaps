#!/usr/bin/env bash
# W2S residual-std check (w2s_resid_check.py): channel 1, FOVs 1-10. CPU. Memory an estimate: one 400-frame field as
# float32 (0.4 GB) and a few same-size copies (GAT, residuals, gain-corrected), ~2.5 GB.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_resid_check.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip \
  figures/micro-diag/w2s.json 1 10
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
