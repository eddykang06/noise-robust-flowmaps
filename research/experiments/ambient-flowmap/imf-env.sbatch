#!/usr/bin/env bash
# IS-gap checks (human, 2026-12-04): a reference environment for iMF's own JAX code, kept outside our PyTorch
# code (human: our implementation stays in PyTorch). Builds the imf-gpu venv (JAX/Flax on CUDA 12, optax, orbax,
# ml_collections, absl, diffusers 0.29.2 for the Flax SD-VAE, CPU torch/torchvision as their code imports them,
# wandb, tqdm, pyyaml), clones github.com/Lyy-iiis/imeanflow at bf60cd7, downloads and unzips the official Flax
# checkpoint iMF-B-2.zip, and checks their modules import. CPU; memory an estimate (pip).
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
ENV=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs/imf-gpu
SRC=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/imf-src
W=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data/weights/imf
[ -x $ENV/bin/python ] || $HOME/.conda/envs/nrfm/bin/python -m venv $ENV
$ENV/bin/pip install -q "jax[cuda12]==0.4.30" "flax==0.8.5" "optax==0.2.3" "orbax-checkpoint==0.6.4" ml_collections absl-py \
  "diffusers==0.29.2" huggingface_hub "numpy<2" scipy tqdm pyyaml pillow requests wandb
$ENV/bin/pip install -q "torch==2.4.1" "torchvision==0.19.1" --index-url https://download.pytorch.org/whl/cpu
[ -d $SRC ] || git clone -q https://github.com/Lyy-iiis/imeanflow.git $SRC
git -C $SRC checkout -q bf60cd7cb653f6628e59d48034b333c5eba445e2 && echo "imeanflow $(git -C $SRC log -1 --format='%h %s')"
[ -s $W/iMF-B-2.zip ] || curl -sfL -o $W/iMF-B-2.zip https://huggingface.co/Lyy0725/iMF/resolve/main/iMF-B-2.zip
sha256sum $W/iMF-B-2.zip; mkdir -p $W/iMF-B-2-flax && unzip -q -o $W/iMF-B-2.zip -d $W/iMF-B-2-flax && find $W/iMF-B-2-flax -maxdepth 3 | head
cd $SRC && JAX_PLATFORMS=cpu WANDB_MODE=disabled $ENV/bin/python -c "
import jax, flax, diffusers, train, imf, utils.fid_util, utils.vae_util
print('jax', jax.__version__, 'flax', flax.__version__, 'diffusers', diffusers.__version__, 'imports ok')"
$ENV/bin/pip freeze | grep -iE '^(jax|jaxlib|flax|optax|orbax|diffusers|torch|numpy)' 
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
