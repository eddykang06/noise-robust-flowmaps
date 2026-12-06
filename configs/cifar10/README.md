# CIFAR-10: when the Gaussian assumption fails

Noise-robust iMF on CIFAR-10 pixels (`configs/cifar10.yaml`): iMF-B/2 on 32 × 32 × 3 images,
unconditional, `norm_p` 0, TF32, no augmentation, 100k steps at global batch 256 (8 GPUs × 32 or
4 × 64), sampled and scored at 1, 2, 4 and 8 steps (FID-50K against the clean train split). These
settings test what happens when the ambient target's assumption, Gaussian noise of the stated σ, fails:
noise of the wrong shape, then a corruption that is not noise at all.

Shared by every setting: the CIFAR-10 train split in [-1, 1] and one fixed class-stratified split
(500 clean images per class, seed 42, `$NRFM_DATA/cifar10/splits/clean0.10-seed42.json`, from
`python -m scripts.prepare_data cifar10`). Every corruption is applied once and stored (float32, not
clipped) under `$NRFM_DATA/cifar10/observed/<fingerprint>/` with a `manifest.json`.

## Settings

Each setting is `configs/cifar10.yaml` plus these overrides (`tests/test_cifar10.py` loads and builds
every row). The base is Gaussian noise of std 0.5.

| setting | overrides |
|---|---|
| clean 10% only | `data.keep_noisy=false` |
| all clean | `corruption.clean_frac=1.0` `corruption.split=null` `corruption.ops=[]` |
| Gaussian, std 0.25 | `corruption.ops=[{name: additive, noise: gaussian, sigma: 0.25, seed: 42}]` |
| Gaussian, std 0.50 | (none: the base) |
| Gaussian, std 0.75 | `corruption.ops=[{name: additive, noise: gaussian, sigma: 0.75, seed: 42}]` |
| Laplace, std 0.50, trained as Gaussian | `corruption.ops=[{name: additive, noise: laplace, sigma: 0.5, seed: 42}]` |
| uniform, std 0.50, trained as Gaussian | `corruption.ops=[{name: additive, noise: uniform, sigma: 0.5, seed: 42}]` |
| blur 0.8 px, trained as clean | `corruption.ops=[{name: blur, sigma_px: 0.8}]` `objective.nongaussian=as_gaussian` |

For example:

```sh
python -m torch.distributed.run --standalone --nproc_per_node=8 -m scripts.train --config configs/cifar10.yaml \
  slug=cifar10_laplace-std0.50 seed=42 "corruption.ops=[{name: additive, noise: laplace, sigma: 0.5, seed: 42}]"
```

How the settings are matched:
- **Noise draws.** Every additive op has `seed: 42`: image i's noise comes from its own generator,
  seeded by (42, i), as the quantile transform of one set of uniforms. The Gaussian settings add the
  same η at different scales; Laplace and uniform apply their quantiles to the same uniforms as the
  base, so they differ from it only in the noise distribution.
- **Blur.** σ_px = 0.8, a normalised 7 × 7 kernel (2⌈3·0.8⌉ + 1), reflect padding, applied separably
  (`src/corrupt.py: blur`). Blurred images are marked non-Gaussian; the objective refuses them unless
  `objective.nongaussian=as_gaussian`, which trains them at their recorded σ (0 here: as clean).

## Noise levels for blur (Ambient Omni)

`scripts/omni_classifier.py` trains a classifier on the first half of the flow map's DiT to tell clean
from blurred images on the flow path, then annotates each blurred image with the smallest noise level
at which it passes as clean (Ambient Diffusion Omni, arXiv 2506.10038; settings in the config's
`classifier` section). Its levels file feeds an additive op with `levels`:

```sh
B="corruption.ops=[{name: blur, sigma_px: 0.8}]"
python -m scripts.omni_classifier train    --config configs/cifar10.yaml slug=cifar10_blur0.8_classifier "$B"
python -m scripts.omni_classifier annotate --config configs/cifar10.yaml slug=cifar10_blur0.8_classifier "$B"
# then: corruption.ops=[{name: blur, sigma_px: 0.8}, {name: additive, noise: gaussian,
#   levels: cifar10/levels/blur0.8_omni-tau0.45.pt, seed: 42}] objective.nongaussian=as_gaussian
```
