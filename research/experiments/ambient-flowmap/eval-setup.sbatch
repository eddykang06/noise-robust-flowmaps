#!/usr/bin/env bash
# Final-eval parity setup (brief, 2026-12-03), CPU: downloads ADM's ImageNet-256 reference batch,
# its released 50k sample batch and its Inception graph, plus iMF's B/2 PyTorch checkpoint and FID
# statistics; prints each array's keys, shapes, dtypes and sha256; builds two venvs from nrfm's
# Python 3.11: adm-tf (TensorFlow 2.15, for ADM's evaluator.py) and imf-jax (JAX/flax CPU and
# diffusers 0.29.2, for iMF's Flax SD-VAE decode). Memory is an estimate (pip and npz headers only).
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
PY=$HOME/.conda/envs/nrfm/bin/python
DATA=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-data
ENVS=/n/data1/hms/dbmi/zitnik/lab/users/edk005/nrfm-envs
ADM=https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches
IMF=https://huggingface.co/Lyy0725/iMF/resolve/main
mkdir -p $DATA/adm $DATA/weights/imf
get() { [ -s "$2" ] || curl -sfL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2" 2>/dev/null || true; ls -l "$2"; }
get $ADM/imagenet/256/VIRTUAL_imagenet256_labeled.npz $DATA/adm/VIRTUAL_imagenet256_labeled.npz
get $ADM/imagenet/256/admnet_guided_upsampled_imagenet256.npz $DATA/adm/admnet_guided_upsampled_imagenet256.npz
get $ADM/classify_image_graph_def.pb $DATA/adm/classify_image_graph_def.pb
for f in iMF-B-2.pth imagenet_256_fid_stats.npz imagenet_256_fid_stats_torch.npz; do get $IMF/$f $DATA/weights/imf/$f; done
sha256sum $DATA/adm/* $DATA/weights/imf/*
$PY - <<PYEOF
import numpy as np, torch, zipfile
for f in ["adm/VIRTUAL_imagenet256_labeled.npz", "adm/admnet_guided_upsampled_imagenet256.npz",
          "weights/imf/imagenet_256_fid_stats.npz", "weights/imf/imagenet_256_fid_stats_torch.npz"]:
    print(f)
    with zipfile.ZipFile("$DATA/" + f) as zf:
        for name in zf.namelist():  # npy headers only; small arrays loaded for their range
            with zf.open(name) as member:
                version = np.lib.format.read_magic(member)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = read(member)
            line = f"  {name}: {shape} {dtype}"
            if np.prod(shape) < 2e7:
                with zf.open(name) as member:
                    a = np.lib.format.read_array(member)
                line += f" range [{a.min():.4g}, {a.max():.4g}]"
            print(line)
sd = torch.load("$DATA/weights/imf/iMF-B-2.pth", map_location="cpu", weights_only=False)
print("pth type", type(sd), list(sd)[:10] if isinstance(sd, dict) else "")
inner = sd
while isinstance(inner, dict) and len(inner) < 10 and not any(torch.is_tensor(v) for v in inner.values()):
    k = next(iter(inner)); print("descend", k); inner = inner[k]
print(len(inner), "entries")
for k, v in list(inner.items()):
    print(" ", k, tuple(v.shape) if torch.is_tensor(v) else type(v))
PYEOF
for env in adm-tf imf-jax; do [ -x $ENVS/$env/bin/python ] || $PY -m venv $ENVS/$env; done
$ENVS/adm-tf/bin/pip install -q "tensorflow[and-cuda]==2.15.1" "numpy<2" scipy requests tqdm
$ENVS/imf-jax/bin/pip install -q "jax[cpu]==0.4.27" "jaxlib==0.4.27" "flax==0.8.5" "diffusers==0.29.2" "numpy<2" "ml-dtypes==0.4.1" transformers huggingface_hub pillow
$ENVS/adm-tf/bin/python -c "import tensorflow as tf; print('tf', tf.__version__)"
$ENVS/imf-jax/bin/python -c "import jax, flax, diffusers; from diffusers.models import FlaxAutoencoderKL; print('jax', jax.__version__, 'flax', flax.__version__, 'diffusers', diffusers.__version__)"
sacct -j $SLURM_JOB_ID -o Elapsed,MaxRSS -n
