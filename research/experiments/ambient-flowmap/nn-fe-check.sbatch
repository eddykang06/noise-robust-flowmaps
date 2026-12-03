#!/usr/bin/env bash
# nn_similarity in final_eval (brief + lead's approved design, 2026-12-03), GPU check:
# (A) spiral: passed in 61665765;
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
# (A) spiral passed in 61665765 (both references recorded); (B) only. The iMF run dir from 61637492 predates #11,
# so re-import on current code; reuse its saved 50k samples only if the setting hash (steps, omega, sampler and
# interval, n, class balance, seed) is the same, which names the samples file.
$PY -m scripts.import_imf $DATA/weights/imf/iMF-B-2.pth $OUT/imf-run runs_dir=$OUT
OLD=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/imf-parity/61637492/run/final_eval
NEW_HASH=$($PY -c "
import hashlib, json; from dataclasses import replace; from src.config import load
cfg = load('$OUT/imf-run/config.yaml')
sampler = {k: v for k, v in cfg.sampler.items() if k not in ('steps', 'omega', 'batch')} | {'t_min': cfg.final_eval['interval'][0], 't_max': cfg.final_eval['interval'][1]}
setting = {'steps': 1, 'omega': 8.0, 'sampler': sampler, 'n_samples': cfg.final_eval['n_samples'],
           'class_balanced': cfg.final_eval['class_balanced'], 'seed': cfg.seed}
print(hashlib.sha1(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:12])")
echo "setting hash now $NEW_HASH; saved by 61637492: $(ls $OLD/*.pt | xargs -n1 basename)"
if [ -f $OLD/$NEW_HASH.pt ]; then mkdir -p $OUT/imf-run/final_eval && cp $OLD/$NEW_HASH.pt $OUT/imf-run/final_eval/ && echo "same setting: samples reused"; else echo "setting differs: resampling"; fi
start=$(date +%s)
$PY -m scripts.final_eval $OUT/imf-run runs_dir=$OUT "final_eval.steps=[1]" "final_eval.omega=[8.0]" \
  "final_eval.metrics=[fid, is, precision_recall, nn_similarity]" final_eval.nn_features=dinov2 final_eval.nn_threshold=0.95
echo "imagenet final_eval with nn: $(( $(date +%s) - start )) s"
ls -la $DATA/imagenet/nn/
$PY -m scripts.nn_plot $OUT/nn-imf.png "iMF-B/2 1-step w8=$(ls $OUT/imf-run/final_eval/*-arrays.npz)" --reference clean
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
