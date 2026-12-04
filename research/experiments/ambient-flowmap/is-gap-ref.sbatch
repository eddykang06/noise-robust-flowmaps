#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04; ours stays PyTorch, iMF's JAX only in the imf-gpu env): official iMF-B/2,
# 1 step, omega 8, [0.4, 0.65].
#  (1) sampler parity: iMF's one-step sample vs ours (src/sampling.imf, imported .pth) on the same noise and labels;
#  (2) iMF's decode + scorer (jax_fid) on our saved 50k latents (61637492);
#  (3) iMF's own just_evaluate, unmodified (their FID/IS on their samples), keeping the images it scores;
#  (4) our scorer on those images.
# Memory an estimate: a 50k uint8 batch (9.8 GB) at a time plus ADM's 2 GB reference batch.
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
HERE=/n/data1/hms/dbmi/zitnik/lab/users/edk005/noise-robust-flowmaps/.wt/ambient-flowmap/research/experiments/ambient-flowmap
OURS=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-isgap
SRC=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/imf-src
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
W=$DATA/weights/imf
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/is-gap/$SLURM_JOB_ID && mkdir -p $OUT
NRFM=$HOME/.conda/envs/nrfm/bin/python
JAX=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-gpu/bin/python
export NRFM_DATA=$DATA NRFM_OUT=$OUT WANDB_MODE=disabled XLA_PYTHON_CLIENT_PREALLOCATE=false
CKPT=$W/iMF-B-2-flax/iMF-B-2   # the orbax checkpoint itself: its parent has no checkpoint_* dirs, and flax
                               # would silently return the untouched target
nvidia-smi --query-gpu=name --format=csv,noheader
echo "ours $(git -C $OURS log -1 --oneline); iMF $(git -C $SRC log -1 --format=%h); Flax checkpoint $CKPT"
cd $OURS && $NRFM -m scripts.import_imf $W/iMF-B-2.pth $OUT/run runs_dir=$OUT
cd $SRC && $JAX $HERE/imf_reference.py parity $CKPT $OUT/parity.npz
cd $OURS && PYTHONPATH=$OURS $NRFM $HERE/imf_ours.py parity $OUT/parity.npz $OUT/run
cd $SRC && $JAX $HERE/imf_reference.py score /n/scratch/users/e/edk005/nrfm/ambient-flowmap/imf-parity/61637492/run/final_eval/40ef0cffdb13.pt $W/imagenet_256_fid_stats.npz
cd $SRC && $JAX $HERE/imf_reference.py official $CKPT $W/imagenet_256_fid_stats.npz $OUT 2>&1 | grep -iE 'fid|inception|best|omega|restor|error|Traceback' | tail -20
cd $OURS && PYTHONPATH=$OURS $NRFM $HERE/imf_ours.py score $OUT/imf_images.npz
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
