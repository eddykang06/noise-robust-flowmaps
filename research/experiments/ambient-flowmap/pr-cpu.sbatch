#!/usr/bin/env bash
# CPU tests of a PR tree ($PR): run ids of every config (for the run-id pins), then the non-GPU suite.
# --mem: main since #24 (MeanFlow U-Net tests) was OOM-killed at 2300M (62257839, 2.0 GB at the kill); 6G until measured.
#   PR=<pr tree> DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
cd $PR && echo "$(git log -1 --oneline)"
export PYTHONPATH=$PR/src:$PR   # flat src/ (import src) or src/nrfm (import nrfm)
python -c "import glob, importlib; load = importlib.import_module('nrfm.config' if glob.glob('src/nrfm') else 'src.config').load; [print(c, load(c, ['slug=test']).run_id) for c in sorted(glob.glob('configs/**/*.yaml', recursive=True))]"
python -m pytest -q -rs
