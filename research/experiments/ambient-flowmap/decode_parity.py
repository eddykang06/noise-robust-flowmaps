"""Final-eval PR, decoding parity (brief bar 2): our latent -> image path against iMF's on a fixed
latent batch (64 seeded validation posterior means, normalized as iMF).
  python decode_parity.py ours <dir>      latents.npz; ours on the GPU (imagenet.to_images) and the
                                          same decoder and quantization on the CPU
  python decode_parity.py compare <dir>   after decode_imf.py: pixel and pre-quantization differences
(run from the PR tree, NRFM_DATA set)."""
import sys
from pathlib import Path

import numpy as np
import torch

from src.datasets import imagenet

mode, out = sys.argv[1], Path(sys.argv[2])
if mode == "ours":
    val = imagenet.load("val")
    z = val.x[torch.randperm(len(val), generator=torch.Generator().manual_seed(0))[:64]].clone()
    np.savez(out / "latents.npz", z=z.numpy(), mean=imagenet.MEAN, std=imagenet.STD)
    gpu = imagenet.to_images(z).permute(0, 2, 3, 1).cpu().numpy()
    vae = imagenet.vae().float().cpu()
    with torch.no_grad():  # 4 latents per CPU pass: a 64-latent pass needs tens of GB
        decoded = torch.cat([vae.decode(c * torch.from_numpy(imagenet.STD) + torch.from_numpy(imagenet.MEAN)).sample
                             for c in z.split(4)])
    cpu = (127.5 * decoded + 128).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    np.savez(out / "ours.npz", gpu=gpu, cpu=cpu, cpu_float=decoded.permute(0, 2, 3, 1).numpy(),
             gpu_name=torch.cuda.get_device_name(), tf32=torch.backends.cudnn.allow_tf32)
else:
    ours, imf = np.load(out / "ours.npz"), np.load(out / "imf.npz")
    print(f"GPU {ours['gpu_name']}, cuDNN TF32 {ours['tf32']}; images {imf['images'].shape} {imf['images'].dtype}")
    for name, a, b in [("ours GPU vs iMF (Flax, CPU)", ours["gpu"], imf["images"]),
                       ("ours CPU vs iMF (Flax, CPU)", ours["cpu"], imf["images"]),
                       ("ours GPU vs ours CPU", ours["gpu"], ours["cpu"])]:
        d = np.abs(a.astype(int) - b.astype(int))
        print(f"{name}: max |pixel diff| {d.max()}, mean {d.mean():.4f}, identical pixels {(d == 0).mean():.4%}, "
              f"pixels off by >1 {(d > 1).mean():.4%}")
    f = np.abs(ours["cpu_float"].astype(np.float64) - imf["float"].astype(np.float64)) * 127.5
    print(f"before quantization, ours CPU vs iMF: max diff {f.max():.4f} levels, mean {f.mean():.5f} levels")
    print("bar 2:", "PASS (pixel-exact)" if np.array_equal(ours["gpu"], imf["images"]) else "not pixel-exact; see above")
