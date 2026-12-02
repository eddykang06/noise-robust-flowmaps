#!/usr/bin/env bash
# Plug-in arm of the unknown-sigma quick pass, rerun after it failed at launch in 61494968
# (argparse in sigma_est.py / train_plugin.py; fixed with parse_intermixed_args): the sigma
# estimator, then ambient iMF with sigma := sigma_hat, 50k updates, evaluated every 10k at 1, 2, 4
# and 8 steps. The oracle and naive arms of 61494968 are not retrained. Requeue-safe. Sized from
# one 100k arm at n = 100k (60274565: 1 h 57 min, 1.06 GB) at half the updates, plus the estimator.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=01:45:00
#SBATCH --requeue
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export NRFM_OUT=/n/scratch/users/e/edk005/nrfm
export OMP_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD
D=research/experiments/ambient-flowmap
LABELS=$NRFM_OUT/ambient-flowmap/sigma-est/s42-d64-n100k-c25-var1.pt
COMMON=(data.n=100000 data.dim=64 model.dim=64 train.steps=50000 train.eval_every=10000
        "sampler.steps=[1, 2, 4, 8]" "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.25}")
nvidia-smi --query-gpu=name --format=csv,noheader
echo "$(git rev-parse --short HEAD)"
python $D/sigma_est.py $LABELS --config $D/spiral-ambient.yaml "${COMMON[@]}"
python $D/train_arm.py --labels $LABELS --config $D/spiral-ambient.yaml "${COMMON[@]}"
