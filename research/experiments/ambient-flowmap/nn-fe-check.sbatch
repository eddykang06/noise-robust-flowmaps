#!/usr/bin/env bash
# nn_similarity in final_eval (brief + lead's approved design, 2026-12-03), GPU check:
# (A) spiral: ambient iMF, Gaussian corruption (sigma^2 ~ U[0, 1], half clean), 2k updates, final_eval with raw nn
#     features: references `clean` and `noisy_signals`;
# (B) ImageNet: the one-time DINOv2 cache of all 1.28M raw training images, then final_eval of the official iMF-B/2
#     samples saved by 61637492 (reused, not resampled) with nn_similarity against ImageNet train.
# Memory an estimate: 1.28M x 1024 float32 features (5.2 GB) + 50k decoded images (9.8 GB) + one shard.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-nnfe}
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/nn-fe-check/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_DATA=$DATA NRFM_OUT=$OUT OMP_NUM_THREADS=1
PY=$HOME/.conda/envs/nrfm/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
GAUSS="corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"
$PY -m scripts.train --config configs/ambient_imf.yaml slug=nnfe runs_dir=$OUT "$GAUSS" train.steps=2000 train.eval_every=2000
RUN=$(ls -d $OUT/nnfe/*/)
$PY -m scripts.final_eval $RUN "final_eval.steps=[1, 2]"
cp -r /n/scratch/users/e/edk005/nrfm/ambient-flowmap/imf-parity/61637492/run $OUT/imf-run
start=$(date +%s)
$PY -m scripts.final_eval $OUT/imf-run runs_dir=$OUT "final_eval.steps=[1]" "final_eval.omega=[8.0]" \
  "final_eval.metrics=[fid, is, precision_recall, nn_similarity]" final_eval.nn_features=dinov2 final_eval.nn_threshold=0.95
echo "imagenet final_eval with nn: $(( $(date +%s) - start )) s"
ls -la $DATA/imagenet/nn/
$PY -m scripts.nn_plot $OUT/nn-imf.png "iMF-B/2 1-step w8=$(ls $OUT/imf-run/final_eval/*-arrays.npz)" --reference clean
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
