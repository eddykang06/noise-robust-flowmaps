"""IS-gap checks, our side (PyTorch, nrfm env, from our tree).
  parity <parity.npz> <run_dir>   our sampler (src/sampling.imf) and the imported official weights on iMF's noise and
                                  labels, 1 step, omega 8, [0.4, 0.65]; compared with iMF's own one-step sample
  decode <latents.pt> <out.npz>   our decode (imagenet.to_images: PyTorch SD-VAE, iMF's quantization) of 50k
                                  latents -> uint8 NCHW images (.npy)
  score <imf_images.npz>          our scorer (final_eval's FID vs iMF's and ADM's statistics, IS, P/R) on the images
                                  iMF's own evaluation produced"""
import sys
from pathlib import Path

import numpy as np
import torch

from src.config import load
from src.data import DEVICE
from src.datasets import imagenet
from src.metrics import FINAL, inception_features
from src.sampling import imf

mode = sys.argv[1]
if mode == "parity":
    from src.training import load_run
    d = np.load(sys.argv[2])
    _, net, _ = load_run(Path(sys.argv[3]))
    z, y = torch.from_numpy(d["z"]).to(DEVICE), torch.from_numpy(d["y"]).long().to(DEVICE)
    ours = imf(net, z, 1, y, 8.0, 0.4, 0.65).cpu().double().numpy()
    theirs = d["x"].astype(np.float64)
    err = np.abs(ours - theirs)
    print(f"one-step sample, ours vs iMF's JAX: max |diff| {err.max():.3g}, mean {err.mean():.3g}, "
          f"relative L2 {np.linalg.norm(ours - theirs) / np.linalg.norm(theirs):.3g} (sample std {theirs.std():.3f})")
elif mode == "decode":
    images = imagenet.to_images(torch.load(sys.argv[2]))
    np.save(sys.argv[3], images.numpy())          # uint8 NCHW; the scorer side transposes
    print("decoded", tuple(images.shape), "->", sys.argv[3])
else:
    cfg = load("configs/imagenet.yaml", ["slug=is-gap"])
    ref = imagenet.final_reference(cfg)
    images = torch.from_numpy(np.load(sys.argv[2])["arr_0"]).permute(0, 3, 1, 2)
    feats, probs = inception_features(images)
    out = {}
    for name in ("fid", "is", "precision_recall"):
        out |= FINAL[name](images, feats, probs, None, ref)
    print("our scorer on iMF's own 50k images:", {k: round(v, 4) for k, v in out.items()})
