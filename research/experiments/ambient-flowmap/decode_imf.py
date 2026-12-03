"""iMF's decode (utils/vae_util.py LatentManager.decode + utils/sample_util.py quantization), without
pmap: Flax SD-VAE ft-MSE (pcuenq/sd-vae-ft-mse-flax), latents * std + mean, decode, NCHW -> NHWC,
clip(127.5 x + 128, 0, 255).astype(uint8). Usage: python decode_imf.py <dir> <hf cache>  (imf-jax env)."""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from diffusers.models import FlaxAutoencoderKL

out, cache = Path(sys.argv[1]), sys.argv[2]
vae, params = FlaxAutoencoderKL.from_pretrained("pcuenq/sd-vae-ft-mse-flax", cache_dir=cache)
d = np.load(out / "latents.npz")
mean = jnp.array([0.86488, -0.27787343, 0.21616915, 0.3738409]).reshape(1, -1, 1, 1)  # iMF's constants
std = jnp.array([4.85503674, 5.31922414, 3.93725398, 3.9870003]).reshape(1, -1, 1, 1)
assert np.allclose(mean.reshape(-1), d["mean"].reshape(-1)) and np.allclose(std.reshape(-1), d["std"].reshape(-1))
z = jnp.asarray(d["z"]) * std + mean   # 4 latents per CPU pass (a 64-latent pass exceeds the job's memory)
samples = jnp.concatenate([vae.apply({"params": params}, z[i:i + 4], method=FlaxAutoencoderKL.decode).sample
                           for i in range(0, len(z), 4)])
samples = samples.transpose(0, 2, 3, 1)
images = jnp.clip(127.5 * samples + 128.0, 0, 255).astype(jnp.uint8)
np.savez(out / "imf.npz", images=np.asarray(images), float=np.asarray(samples))
