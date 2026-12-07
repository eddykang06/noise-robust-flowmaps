#!/usr/bin/env bash
# Hagen 20x actin preparation and checks (hagen_prep.py; brief 2026-12-07): split, transform, input scaling,
# foreground-filter sweep. CPU. Memory an estimate: uint16 stacks (1.7 GB) + normalized clean and noisy images
# (3 GB) + pooled pixel arrays (2.6 GB): 16G.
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
$HOME/.conda/envs/nrfm/bin/python hagen_prep.py $C/hagen $C/hagen-prep
cp $C/hagen-prep/hagen-prep.json $C/hagen-prep/hagen-filter.png figures/candidates/
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
