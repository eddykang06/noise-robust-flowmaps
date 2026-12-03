#!/usr/bin/env bash
# Adds torchvision to the nrfm env (human, via lead, 2026-12-03): the release paired with torch 2.14.1+cu126,
# installed without dependencies so torch cannot change; then versions, pip check, a CPU gaussian_blur smoke.
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PY=$HOME/.conda/envs/nrfm/bin/python
$PY -c "import torch; print('before: torch', torch.__version__, 'cuda', torch.version.cuda)"
$PY -m pip install -q --no-deps "torchvision==0.29.1+cu126" --index-url https://download.pytorch.org/whl/cu126
$PY -m pip show torchvision | grep -i '^version\|^requires'
$PY -m pip check || true
$PY -c "import torch, torchvision; from torchvision.transforms.functional import gaussian_blur; print('after: torch', torch.__version__, 'torchvision', torchvision.__version__); print('blur ok', gaussian_blur(torch.rand(1, 3, 8, 8), [5, 5], [1.0, 1.0]).shape)"
