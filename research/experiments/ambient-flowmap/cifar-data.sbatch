#!/usr/bin/env bash
# CIFAR-10 (170 MB archive, MD5-checked) and its class-stratified 10% split into $NRFM_DATA, for the iMF
# CIFAR smoke. CPU; memory an estimate (the 50k float images, 0.6 GB, plus the archive).
#   PR=<tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
cd $PR && git log -1 --oneline
# The Toronto server ran at ~80 KB/s (62012900, cancelled at 37 MB): resume with curl; prepare_data then
# uses the archive and checks its published MD5.
A=$NRFM_DATA/cifar10/cifar-10-python.tar.gz && mkdir -p $(dirname $A)
for i in $(seq 10); do curl -sSfL -C - -o $A https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz && break || sleep 30; done
python -m scripts.prepare_data cifar10
ls -la $NRFM_DATA/cifar10 $NRFM_DATA/cifar10/splits
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
