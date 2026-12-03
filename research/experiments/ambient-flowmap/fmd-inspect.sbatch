#!/usr/bin/env bash
# FMD dataset analysis (brief, FMD pipeline, 2026-12-03): download the 12 configurations and the mixed
# test set from the authors' Google Drive (IDs from yinhaoz/denoising-fluorescence download_dataset.sh)
# into $NRFM_DATA/fmd/raw, then fmd_inspect.py. CPU; memory is an estimate (50 frames of 512x512 at once).
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PY=$HOME/.conda/envs/nrfm/bin/python
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
DST=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/fmd/raw && mkdir -p $DST && cd $DST
declare -A ID=([Confocal_BPAE_B]=1juaumcGn5QlFRXRQyrqfbZBhF7oX__iW [Confocal_BPAE_G]=1Zofz11VmI1JfRIMF7rq40RVjpzM6A9vg
  [Confocal_BPAE_R]=1QoD_vMvFdFg7yREfen3t-SGLFcnLg9YQ [Confocal_FISH]=1SxmsythWfxnfKJfGWpT_7Adebi8jUK98
  [Confocal_MICE]=11aflcrcatFRkv7EabjWjdlpT0DYRbUDZ [TwoPhoton_BPAE_B]=1yVD_H_ZfNNSma5vtHZM_DTnSv1Bo1tfk
  [TwoPhoton_BPAE_G]=125nqTfQQG1-YVUs256b2vTwt4aUNCgBt [TwoPhoton_BPAE_R]=1rwxG6LYcKeiBKNT3Oq9lvwKu8mV3rz9P
  [TwoPhoton_MICE]=1lhsFAlXsXk26yqHzT0_-3R8MUb7G0NVa [WideField_BPAE_B]=19rl8zFzfXIZ2drgodCGutLPLzL4kJq6d
  [WideField_BPAE_G]=1H67O6GqIkIlQSX-n0vfMWGPwmd4zOHQr [WideField_BPAE_R]=19HXb2Ftrb-M7Lr9ZlHWMcnNT0Sbu85YL
  [test_mix]=13bAS6Ipuk2xZkF99FTdanJ3fenvA3QDj)
for name in "${!ID[@]}"; do
  [ -d $name ] && continue
  curl -sfL -o $name.tar "https://drive.usercontent.google.com/download?id=${ID[$name]}&export=download&confirm=t"
  echo "$name $(stat -c %s $name.tar) bytes sha256 $(sha256sum $name.tar | cut -c1-16)"
  tar -xf $name.tar && rm $name.tar
done
du -sh $DST; du -sh $DST/* | sort -k2
$PY $HERE/fmd_inspect.py $DST
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
