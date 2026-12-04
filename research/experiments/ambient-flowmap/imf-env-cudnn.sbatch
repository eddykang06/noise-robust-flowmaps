#!/usr/bin/env bash
# IS-gap checks: pin the imf-gpu env's cuDNN to the release jaxlib 0.4.30 was built against (9.1.1.17); pip had
# pulled cuDNN 9.28, with which XLA's convolutions failed on a V100 (61772273). CPU; memory an estimate.
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
ENV=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-gpu
$ENV/bin/pip install -q "nvidia-cudnn-cu12==9.1.1.17"
$ENV/bin/pip freeze | grep -iE '^(jax|jaxlib|nvidia-cudnn)'
