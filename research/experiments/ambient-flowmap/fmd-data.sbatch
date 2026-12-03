#!/usr/bin/env bash
# FMD PR (brief, 2026-12-03): assemble the cached layout for the confocal and two-photon setups from the
# downloaded release (prepare_data fmd; downloads skipped where present), then the residual-Gaussianity
# report (fmd_residuals.py). CPU; memory is an estimate (one setup's frames in float64 for the noise fit).
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-fmd}
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data PYTHONPATH=$PR OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$HOME/.conda/envs/nrfm/bin/python
cd $PR && echo "PR $(git log -1 --oneline)"
$PY -m scripts.prepare_data fmd
du -sh $NRFM_DATA/fmd/*/ | grep -v raw
$PY $HERE/fmd_residuals.py
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
