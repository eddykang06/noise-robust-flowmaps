#!/usr/bin/env bash
# hagen_pilot.py on one arm's Hagen pilot snapshots, on O2 (the Modal pilot budget is spent; arm B's evaluation hit
# its 20-min Modal timeout). Data root: the assembled arrays plus the shared weights (symlink). Tree: the pilot's
# clone of claude/x-prediction 66f3b56. Memory: not yet measured on O2 (Modal gave 64 GB unmeasured); 24G.
#   RUN=<run dir> SNAPS="<ckpt ...>" DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu,gpu_quad
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
TREE=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-pilot-tree
export NRFM_DATA=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/hagen-data PYTHONPATH=$TREE/src:$TREE
HERE=$SLURM_SUBMIT_DIR/research/experiments/ambient-flowmap
nvidia-smi --query-gpu=name --format=csv,noheader
cd $TREE && git log -1 --oneline
python $HERE/hagen_pilot.py $RUN $RUN/eval $SNAPS
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
