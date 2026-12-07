#!/usr/bin/env bash
# Hagen 20x actin through the data module (prepare_data hagen, branch claude/x-prediction): split, transform, calibrated
# foreground cuts -> $D/hagen/{clean,noisy}.npy, meta.json. CPU. Memory: hagen_prep (same arrays) peaked at 12.1 GB
# (62073223): 18G.
#   PR=<tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=01:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
D=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-data && mkdir -p $D/hagen/raw
for f in actin-20x-noise1-highsnr.tif actin-20x-noise1-lowsnr.tif; do
  ln -sfn /n/scratch/users/e/edk005/nrfm/ambient-flowmap/candidates/hagen/$f $D/hagen/raw/$f
done
cd $PR && git log -1 --oneline
NRFM_DATA=$D PYTHONPATH=$PR/src:$PR python -m scripts.prepare_data hagen
ls -la $D/hagen && python -c "import json; m = json.load(open('$D/hagen/meta.json')); print({k: m[k] for k in ('a', 'b', 'lo', 'hi', 'cut')}, len(m['train']), len(m['test']))"
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
