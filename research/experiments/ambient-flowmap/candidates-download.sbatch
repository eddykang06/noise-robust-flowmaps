#!/usr/bin/env bash
# Candidate W2S replacements (lead, 2026-12-07): download and layout. Hagen et al. 2021 (GigaDB 100888, CC0) subset 04
# (20x widefield, actin and mito, high/low SNR; 4 x 0.84 GB) and EMDiffuse (Zenodo 8136295, 5.24 GB zip); then the
# TIFF page counts and shapes, and the EMDiffuse layout. CPU; memory an estimate (curl, unzip, one image at a time).
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
D=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/candidates && mkdir -p $D/hagen $D/emdiffuse
get() {  # get <url> <file>
  for i in $(seq 10); do curl -sSfL -C - -o "$2" "$1" && return 0 || sleep 30; done; return 1
}
H=https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100888
for f in 04-actin-20x-noise1/actin-20x-noise1-highsnr.tif 04-actin-20x-noise1/actin-20x-noise1-lowsnr.tif \
         04-mito-20x-noise1/mito-20x-noise1-highsnr.tif 04-mito-20x-noise1/mito-20x-noise1-lowsnr.tif; do
  get $H/$f $D/hagen/$(basename $f)
done
get https://zenodo.org/api/records/8136295/files/EMDiffuse_dataset.zip/content $D/emdiffuse/EMDiffuse_dataset.zip
ls -l $D/hagen $D/emdiffuse
cd $D/emdiffuse && unzip -l EMDiffuse_dataset.zip > listing.txt && head -30 listing.txt && tail -3 listing.txt
awk 'NR>3 && $4 ~ /\./ {n=split($4,p,"/"); d=""; for(i=1;i<n;i++) d=d p[i] "/"; print d}' listing.txt | sort | uniq -c | sort -k2 | head -60
unzip -q -o EMDiffuse_dataset.zip -d extracted && du -sh extracted
$HOME/.conda/envs/nrfm/bin/python -I - $D <<'PY'
import sys
from pathlib import Path
from PIL import Image
import numpy as np
d = Path(sys.argv[1])
for f in sorted((d / "hagen").glob("*.tif")):
    im = Image.open(f)
    a = np.asarray(im)
    print(f.name, "pages", im.n_frames, "mode", im.mode, "shape", a.shape, a.dtype, "range", a.min(), a.max())
files = sorted(p for p in (d / "emdiffuse" / "extracted").rglob("*") if p.is_file())
print("emdiffuse files", len(files))
for p in files[:3] + files[-3:]:
    im = Image.open(p)
    a = np.asarray(im)
    print(p.relative_to(d), im.mode, a.shape, a.dtype, a.min(), a.max())
PY
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
