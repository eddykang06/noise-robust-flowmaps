#!/usr/bin/env bash
# FMD vs W2S data diagnostics (brief, 2026-12-06): micro_diag.py on one dataset ($DATASET: fmd or w2s), training
# fields only; JSON + figures to the experiment folder's figures/. CPU. Memory: FMD peaked at 1.5 GB (62011169);
# a W2S field is 400 frames (0.4 GB as float32, a few copies at once), read one at a time from the zip: 6G.
#   DATASET=fmd|w2s DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=06:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
MAIN=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-diag
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data PYTHONPATH=$MAIN OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "main $(git -C $MAIN log -1 --oneline)"
$HOME/.conda/envs/nrfm/bin/python $HERE/micro_diag.py $DATASET $HERE/figures/micro-diag /n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s/W2S_raw.zip
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
