#!/usr/bin/env bash
# token_mixing.py (CPU): imfDiT token mixing and RoPE use, Hagen (init, pilot B 20k) vs ImageNet latents (init,
# official iMF-B/2). Memory: two B-size models and a 2.2 GB checkpoint on CPU; not yet measured: 12G.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
TREE=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-pilot-tree
export PYTHONPATH=$TREE/src:$TREE NRFM_DATA=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-data
HERE=$SLURM_SUBMIT_DIR/research/experiments/ambient-flowmap
cd $TREE && git log -1 --oneline
python $HERE/token_mixing.py /n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-pilot2/hagen-pilot2-B/noise_robust_imf-s42-2339ad5e/ckpt-step20000.pt \
  /n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/weights/imf/iMF-B-2.pth
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
