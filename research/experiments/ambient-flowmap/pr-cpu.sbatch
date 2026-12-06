#!/usr/bin/env bash
# CPU tests of a PR tree ($PR): run ids of every config (for the run-id pins), then the non-GPU suite.
# --mem: 4G was OOM-killed in the CIFAR-10 tests (62012061, 62012224); 12G until a peak is measured.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
cd $PR && echo "$(git log -1 --oneline)"
python -c "import glob; from src.config import load; [print(c, load(c, ['slug=test']).run_id) for c in sorted(glob.glob('configs/**/*.yaml', recursive=True))]"
python -m pytest -q -rs
