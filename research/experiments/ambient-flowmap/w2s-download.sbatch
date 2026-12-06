#!/usr/bin/env bash
# FMD vs W2S diagnostics (brief, 2026-12-06): download W2S raw (datasets.epfl.ch/w2s/W2S_raw.zip, 43.7 GB by
# Content-Range) to $RI_SCRATCH, list it and show one member's format. Extraction of the training-field subset
# follows once the layout is known. CPU; curl peaked at 22 MB (62010168); 1G leaves room for loading the one sample member.
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=06:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
D=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/w2s && mkdir -p $D && cd $D
# HTTP/1.1 and resume: the first attempt (62010168) died at 8.4 GB with an HTTP/2 stream error (curl 92).
for i in $(seq 20); do
  [ -s W2S_raw.zip ] && [ $(stat -c %s W2S_raw.zip) -eq 43741130161 ] && break
  curl --http1.1 -sSfL -C - -o W2S_raw.zip https://datasets.epfl.ch/w2s/W2S_raw.zip || sleep 30
done
ls -l W2S_raw.zip; sha256sum W2S_raw.zip | cut -c1-16
unzip -l W2S_raw.zip > listing.txt; head -25 listing.txt; echo ...; tail -5 listing.txt
awk 'NR>3 {print $4}' listing.txt | sed 's|/[^/]*$||' | sort | uniq -c | head -20
first=$(awk 'NR>3 && $1>0 {print $4; exit}' listing.txt); echo "first member: $first"
unzip -o -q W2S_raw.zip "$first" -d sample && $HOME/.conda/envs/nrfm/bin/python - "$D/sample/$first" <<'PY'
import sys
import numpy as np
p = sys.argv[1]
if p.endswith(".npy"):
    a = np.load(p, mmap_mode="r")
else:
    from PIL import Image
    im = Image.open(p); print("PIL mode", im.mode, "size", im.size, "frames", getattr(im, "n_frames", 1)); a = np.asarray(im)
print(p, a.shape, a.dtype, "range", a.min(), a.max())
PY
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
