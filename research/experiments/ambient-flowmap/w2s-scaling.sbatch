#!/usr/bin/env bash
# W2S pilot input scaling check (w2s_scaling.py; brief 2026-12-07). CPU. Memory an estimate: arm B's tiles
# (76 x 81 x 3 x 256^2 float32, 4.8 GB) plus per-channel copies for the quantiles: 16G.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
D=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s-data && mkdir -p $D && ln -sfn ../w2s/pilot $D/w2s
export NRFM_DATA=$D PYTHONPATH=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-diag   # old layout: w2s_pilot imports src
cd $HERE
$HOME/.conda/envs/nrfm/bin/python w2s_scaling.py figures/w2s-pilot/scaling.json
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
