#!/usr/bin/env bash
# PR B (brief, official iMF-B/2 parity): key/shape mapping of iMF-B-2.pth onto our imfDiT_B_2 (imf_keys.py).
# CPU; memory an estimate (two copies of a 131M-parameter model).
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-b}
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
export PYTHONPATH=$PR NRFM_OUT=/tmp
cd $PR && echo "PR $(git log -1 --oneline)"
$HOME/.conda/envs/nrfm/bin/python $HERE/imf_keys.py /n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/weights/imf/iMF-B-2.pth
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
