#!/usr/bin/env bash
# gmm_summary.py on the direction's runs file (CPU, seconds). Memory: a JSON file and one figure; not measured: 1G.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
D=$SLURM_SUBMIT_DIR/research
python $D/experiments/ambient-flowmap/gmm_summary.py $D/runs/ambient-flowmap.jsonl $D/experiments/ambient-flowmap/figures/gmm
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
