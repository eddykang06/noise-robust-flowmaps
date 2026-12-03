#!/usr/bin/env bash
# M4Raw analysis (brief, data pipelines, 2026-12-03): metadata tables and one training examination
# from huggingface.co/datasets/mylyu/M4Raw_brain (v1.6.0, CC-BY-4.0) into $NRFM_DATA/m4raw, then
# m4raw_inspect.py. CPU; memory is an estimate (three repetitions of one volume, complex).
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PY=$HOME/.conda/envs/nrfm/bin/python
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
DST=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/m4raw
$PY -c "import h5py" 2>/dev/null || { echo "h5py missing in nrfm"; exit 1; }
$PY - <<PYEOF
from huggingface_hub import snapshot_download
snapshot_download("mylyu/M4Raw_brain", repo_type="dataset", revision="v1.6.0", local_dir="$DST",
                  allow_patterns=["metadata/*", "H5_FORMAT.md", "DATA_CARD.md", "LICENSE", "multicoil_train/2022061003_*.h5"])
PYEOF
ls $DST/multicoil_train $DST/metadata
SCAN=$(ls $DST/multicoil_train | head -1 | cut -d_ -f1)
$PY $HERE/m4raw_inspect.py $DST $SCAN
grep -n -i 'noise\|prescan\|average\|oversampl' $DST/H5_FORMAT.md $DST/DATA_CARD.md | head -30
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
