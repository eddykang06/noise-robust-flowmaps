"""IS-gap checks, iMF's side: iMF's own JAX code (github.com/Lyy-iiis/imeanflow at bf60cd7), run in the separate
imf-gpu env; nothing here enters our PyTorch code. Run from their repo.
  official <flax_ckpt> <stats.npz> <out>   their just_evaluate, unmodified, with their eval config (1 step, omega 8,
                                           interval [0.4, 0.65], 50k, EMA); saves the uint8 images their scorer sees
  score <latents.pt> <stats.npz>           their decode (LatentManager, Flax SD-VAE) and scorer (jax_fid) on our 50k
                                           latents (normalized NCHW, as their sampler hands them to decode)
  score_images <images> <stats.npz>        their scorer (jax_fid FID and Inception score) on uint8 images (.npz NHWC or .npy NCHW)
  parity <flax_ckpt> <out.npz>             their one-step sampler on fixed noise and labels (256 samples)"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

import train
from configs.load_config import get_config
from utils import fid_util
from utils.vae_util import LatentManager

mode = sys.argv[1]
if mode == "official":
    ckpt, stats, out = sys.argv[2:]
    config = get_config("eval")
    config.load_from, config.fid.cache_ref = ckpt, stats
    from utils import ckpt_util
    restore = ckpt_util.restore_checkpoint

    def checked(state, workdir):           # same check for their unmodified just_evaluate
        restored = restore(state, workdir)
        assert jax.tree_util.tree_reduce(lambda a, b: a or b, jax.tree_util.tree_map(
            lambda a, b: bool((a != b).any()), restored.ema_params, state.ema_params)), "nothing restored"
        return restored
    train.restore_checkpoint = checked
    original = fid_util.compute_stats

    def keep(samples, *args, **kwargs):
        np.savez(f"{out}/imf_images.npz", arr_0=np.asarray(samples))
        return original(samples, *args, **kwargs)
    fid_util.compute_stats = keep
    train.just_evaluate(config, f"{out}/work")

elif mode == "score":
    import torch
    latents, stats = sys.argv[2:]
    z = torch.load(latents).numpy()
    manager, images = LatentManager("mse", 80, 32), []
    for i in range(0, len(z), 80):            # as utils/sample_util.run_p_sample_step
        x = manager.decode(jnp.asarray(z[i:i + 80])).transpose(0, 2, 3, 1)
        images.append(np.asarray(jnp.clip(127.5 * x + 128.0, 0, 255).astype(jnp.uint8)))
    images = np.concatenate(images)
    got = fid_util.compute_stats(images, fid_util.build_jax_inception())
    ref = fid_util.get_reference(stats)
    fid = fid_util.compute_fid(ref["mu"], got["mu"], ref["sigma"], got["sigma"])
    print(f"their scorer on our 50k: FID {fid:.4f}, IS {fid_util.compute_inception_score(got['logits'])[0]:.2f}")

elif mode == "score_images":
    path, stats = sys.argv[2:]
    images = np.load(path, mmap_mode="r") if path.endswith(".npy") else np.load(path)["arr_0"]
    if images.shape[1] == 3:                       # NCHW (.npy from imf_ours.py decode) -> NHWC, as their scorer takes
        images = np.ascontiguousarray(images.transpose(0, 2, 3, 1))
    got = fid_util.compute_stats(images, fid_util.build_jax_inception())
    ref = fid_util.get_reference(stats)
    fid = fid_util.compute_fid(ref["mu"], got["mu"], ref["sigma"], got["sigma"])
    print(f"their scorer on {path}: FID {fid:.4f}, IS {fid_util.compute_inception_score(got['logits'])[0]:.2f}")

else:
    from imf import iMeanFlow
    from utils.ckpt_util import restore_checkpoint
    from utils.lr_utils import lr_schedules
    from utils.trainstate_util import create_train_state
    ckpt, out = sys.argv[2:]
    config = get_config("eval")
    model = iMeanFlow(**config.model.to_dict(), eval=True)          # as just_evaluate
    init = create_train_state(jax.random.key(0), config, model, 32, lr_schedules(config, 1000))
    state = restore_checkpoint(init, ckpt)
    moved = jax.tree_util.tree_reduce(lambda a, b: a + b, jax.tree_util.tree_map(
        lambda a, b: float(jnp.abs(a - b).sum()), state.ema_params, init.ema_params))
    assert moved > 0, f"{ckpt}: nothing restored (flax returns the target unchanged when it finds no checkpoint)"
    print(f"restored EMA weights: summed |restored - init| = {moved:.4g}, step {int(state.step)}")
    z = np.random.default_rng(0).standard_normal((256, 32, 32, 4)).astype(np.float32)   # NHWC, as generate
    y = (np.arange(256) * 7) % 1000
    x = model.apply({"params": state.ema_params}, jnp.asarray(z), jnp.asarray(y), 0, jnp.linspace(1.0, 0.0, 2),
                    8.0, 0.4, 0.65, method=model.sample_one_step)
    np.savez(out, z=z.transpose(0, 3, 1, 2), y=y, x=np.asarray(x).transpose(0, 3, 1, 2))
    print("parity sample written", out)
