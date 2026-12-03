#!/usr/bin/env bash
# M4Raw noise follow-up (m4raw_inspect2.py) on the examination already downloaded. CPU.
# from huggingface.co/datasets/mylyu/M4Raw_brain (v1.6.0, CC-BY-4.0) into $NRFM_DATA/m4raw, then
# m4raw_inspect2.py. CPU; memory is an estimate (three repetitions of one volume, complex).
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
ls $DST/multicoil_train $DST/metadata
SCAN=$(ls $DST/multicoil_train | head -1 | cut -d_ -f1)
$PY $HERE/m4raw_inspect2.py $DST $SCAN
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
