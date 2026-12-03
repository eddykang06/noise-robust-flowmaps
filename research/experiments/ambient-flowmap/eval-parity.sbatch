#!/usr/bin/env bash
# Final-eval PR (brief, 2026-12-03), ImageNet 256: evaluator parity (bar 1), check 1 and check 2.
# Builds 50k ADM-cropped real val images, runs ADM's unmodified evaluator.py (TF 2.15, adm-tf env)
# on ADM's released sample batch and on the real images against VIRTUAL_imagenet256_labeled.npz,
# dumps its pool features, then scores both batches with our final-eval metrics (eval_parity.py).
# Memory: ADM stages peaked at 6.8 GB (61624928); ours holds one 9.8 GB batch plus the 2 GB reference (~14 GB est.).
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=22G
#SBATCH --time=03:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
PR=${PR:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-eval}
NRFM=$HOME/.conda/envs/nrfm/bin/python
TF=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/adm-tf/bin
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
REF=$DATA/adm/VIRTUAL_imagenet256_labeled.npz
SAMPLE=$DATA/adm/admnet_guided_upsampled_imagenet256.npz
REAL=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/eval-parity/real_val_adm256.npz
OUT=${OUT:-/n/scratch/users/e/edk005/nrfm/ambient-flowmap/eval-parity/$SLURM_JOB_ID} && mkdir -p $OUT   # set OUT to reuse a run's ADM outputs
export NRFM_DATA=$DATA NRFM_OUT=$OUT OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONPATH=$PR
nvidia-smi --query-gpu=name --format=csv,noheader
cd $PR && echo "PR $(git log -1 --oneline)"
[ -s $REAL ] || $NRFM $HERE/make_real.py $REAL
# ADM's evaluator, unmodified, from guided-diffusion main; its Inception graph from the setup job.
ADMSHA=$(curl -s https://api.github.com/repos/openai/guided-diffusion/commits/main | $NRFM -c "import json,sys; print(json.load(sys.stdin)['sha'])")
cd $OUT && [ -s evaluator.py ] || curl -sfL -o evaluator.py https://raw.githubusercontent.com/openai/guided-diffusion/$ADMSHA/evaluations/evaluator.py
ln -sf $DATA/adm/classify_image_graph_def.pb classify_image_graph_def.pb
echo "guided-diffusion $ADMSHA evaluator.py sha256 $(sha256sum evaluator.py | cut -c1-16)"
$TF/pip install -q "numpy==1.23.5" "scipy==1.11.4"   # evaluator.py uses np.bool (numpy < 1.24); scipy paired
$TF/python -c "import tensorflow as tf; print('TF', tf.__version__, 'GPUs', tf.config.list_physical_devices('GPU'))"
[ -s adm_sample.txt ] || $TF/python evaluator.py $REF $SAMPLE | tee adm_sample.txt
[ -s adm_real.txt ] || $TF/python evaluator.py $REF $REAL | tee adm_real.txt
[ -s tf_acts.npz ] || $TF/python $HERE/adm_dump.py $OUT/tf_acts.npz $REF $SAMPLE $REAL
cd $PR && $NRFM $HERE/eval_parity.py $OUT/tf_acts.npz $SAMPLE $OUT/adm_sample.txt $REAL $OUT/adm_real.txt
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
