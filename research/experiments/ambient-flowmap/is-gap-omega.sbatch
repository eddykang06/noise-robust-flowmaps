#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04): IS and FID against omega with our pipeline (PyTorch): official iMF-B/2
# imported, final_eval at 1 step, interval [0.4, 0.65], omega 6, 7, 9, 10 (8 is in 61637492: FID 3.398, IS 268.0).
# Memory: 61637492 peaked at 20.2 GB for one setting.
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=05:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
OURS=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-isgap
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap-omega/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=$DATA NRFM_OUT=$OUT
PY=$HOME/.conda/envs/nrfm/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
cd $OURS && echo "ours $(git log -1 --oneline)"
$PY -m scripts.import_imf $DATA/weights/imf/iMF-B-2.pth $OUT/run runs_dir=$OUT
$PY -m scripts.final_eval $OUT/run "final_eval.steps=[1]" "final_eval.omega=[6.0, 7.0, 9.0, 10.0]" "final_eval.metrics=[fid, is, precision_recall]"
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
