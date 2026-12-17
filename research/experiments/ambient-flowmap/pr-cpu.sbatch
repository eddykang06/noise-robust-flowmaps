#!/usr/bin/env bash
# CPU tests of a PR tree ($PR): run ids of every config (for the run-id pins), then the non-GPU suite.
# --mem: 11G ran out of memory in PR #35's CPU suite (63263010). At 32G the sampled MaxRSS was 7.2 GB (63264638), which
# misses the short spike that killed the 11G job: 16G.
#   PR=<pr tree> [TESTS="<paths>"] DESC=... interns/bin/submit <this>   (TESTS: only those, while developing)
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NRFM_OUT=/tmp
cd $PR && echo "$(git log -1 --oneline)"
export PYTHONPATH=$PR/src:$PR   # flat src/ (import src) or src/nrfm (import nrfm)
python -c "import glob, importlib; load = importlib.import_module('nrfm.config' if glob.glob('src/nrfm') else 'src.config').load; [print(c, load(c, ['slug=test']).run_id) for c in sorted(glob.glob('configs/**/*.yaml', recursive=True))]"
python -m pytest -q -rs ${TESTS:-}
