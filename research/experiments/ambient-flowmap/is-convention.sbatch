#!/usr/bin/env bash
# PR B: Inception-score convention gap (is_convention.py) on ADM's released 50k samples. Memory: 9.8 GB batch.
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-b}
export NRFM_DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data PYTHONPATH=$PR
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && $HOME/.conda/envs/nrfm/bin/python $HERE/is_convention.py $NRFM_DATA/adm/admnet_guided_upsampled_imagenet256.npz
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
