#!/usr/bin/env bash
# Corruption-pipeline PR (brief, 2026-12-03): per-dataset noise statistics (corrupt_stats.py), and the spiral's
# noisy samples under old main c75dc10 vs the PR (same distribution, different draws). CPU; memory an estimate.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-corrupt}
OLD=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-c75dc10
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/corrupt-stats/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data NRFM_OUT=/tmp OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
PY=$HOME/.conda/envs/nrfm/bin/python
[ -d $OLD ] || git -C $PR worktree add -q --detach $OLD c75dc10
cd $PR && echo "PR $(git log -1 --oneline)"
PYTHONPATH=$PR $PY $HERE/corrupt_stats.py $OUT/new.npz
cd $OLD && PYTHONPATH=$OLD $PY $HERE/spiral_old.py $OUT/old.npz
$PY - <<PYEOF
import numpy as np
from scipy import stats
old, new = np.load("$OUT/old.npz"), np.load("$OUT/new.npz")
so, sn = old["sigma"], new["sigma"]
zo = ((old["x"] - new["clean"]) [so > 0] / so[so > 0, None]).ravel()
zn = ((new["x"] - new["clean"]) [sn > 0] / sn[sn > 0, None]).ravel()
print(f"spiral old vs new: same clean data {np.array_equal(old['x'][so == 0], new['clean'][so == 0])}; noisy share {np.mean(so > 0):.4f} vs {np.mean(sn > 0):.4f}; "
      f"same noisy set {np.array_equal(so > 0, sn > 0)}; max |x_old - x_new| {np.abs(old['x'] - new['x']).max():.3f}")
print(f"  sigma^2 KS p {stats.ks_2samp(so[so > 0] ** 2, sn[sn > 0] ** 2).pvalue:.3f}; z std {zo.std():.4f} vs {zn.std():.4f}; "
      f"z KS p (100k each) {stats.ks_2samp(zo[:100000], zn[:100000]).pvalue:.3f}")
PYEOF
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
