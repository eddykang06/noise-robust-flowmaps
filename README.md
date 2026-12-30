<h1 align="center">Noise-Robust Flow Maps</h1>

<p align="center"><img src="docs/static/images/method.png" alt="Method: (a) a noisy sample y lies on the interpolant at t_sigma and is renoised to tilde x_t; (b) noisy velocity targets at tilde x_t average to the marginal velocity, tangent to the ODE trajectory" width="100%"></p>

Train a few-step generative model (a flow map) on a mix of clean and noisy data, and sample clean data in one or a few
steps. Noisy samples are used exactly, without denoising them first.

Project page: <https://eddykang.com/noise-robust-flowmaps>

## Method

For a noisy sample $y = x_0 + \sigma\eta$ with known $\sigma$:

1. **Add the missing noise.** For $t > t_\sigma = \sigma/(1+\sigma)$, renoise $y$ to $\tilde x_t$, which has the same law
   as a clean interpolant sample $x_t$ (Daras et al., 2024).
2. **Unbiased target.** Combine $y$ and $\tilde x_t$ into a velocity target $\hat v$ whose conditional mean is the true
   velocity.
3. **Plug in.** Use $\hat v$ wherever a flow-map loss uses $\epsilon - x_0$. Noisy samples train only times above their
   noise level, and the clean subset covers the rest.

Each config picks the flow map: MeanFlow (Geng et al., 2025) for CIFAR-10 and Hagen, improved MeanFlow (iMF) for the
spiral, FMD, ImageNet and MNIST. The target is in `src/nrfm/objectives/noise_robust.py`.

## Quick start

Requires Python 3.11 and, for GPU training, CUDA 12.6 (the pinned `torch==2.14.1+cu126` build).

```sh
git clone https://github.com/eddykang06/noise-robust-flowmaps.git && cd noise-robust-flowmaps
conda create -n nrfm python=3.11 && conda activate nrfm
pip install -r requirements.txt
pip install -e .                  # the nrfm package (src/nrfm)
export NRFM_OUT=/path/to/runs     # run outputs
export NRFM_DATA=/path/to/data    # datasets and metric networks (default: data/)
```

Prepare the data you need, once:

```sh
python -m scripts.prepare_data inception    # Inception network for FID (image datasets)
python -m scripts.prepare_data cifar10      # CIFAR-10 and its 10% clean split
python -m scripts.prepare_data hagen        # Hagen et al. (2021) fluorescence microscopy
python -m scripts.prepare_data fmd          # FMD fluorescence microscopy, 6.3 GB
python -m scripts.prepare_data mnist        # MNIST and its metric classifier
python -m scripts.prepare_data imagenet-download && python -m scripts.prepare_data imagenet-assemble --split train
```

The spiral needs no data. ImageNet latents are 41 GB, so assemble `--split val` as well.

## Experiments

| config | data | flow map |
|---|---|---|
| `configs/cifar10.yaml` | CIFAR-10, 10% clean, 90% Gaussian noise (σ = 0.5) | MeanFlow, U-Net |
| `configs/cifar10/` | CIFAR-10 runs: noise levels, non-Gaussian noise, baselines. `run_all.sh` launches them ([README](configs/cifar10/README.md)) | MeanFlow |
| `configs/cifar10_imf.yaml` | as `cifar10.yaml` | iMF, DiT-B/2 |
| `configs/hagen.yaml` | fluorescence microscopy, real noise, 10% clean fields | MeanFlow, U-Net |
| `configs/fmd.yaml` | fluorescence microscopy, real noise | iMF |
| `configs/noise_robust_imf.yaml` | two-armed spiral in 64-D (`imf.yaml`: clean) | iMF |
| `configs/imagenet.yaml` | ImageNet 256 latents, class-conditional | iMF, DiT-B/2 |
| `configs/mnist.yaml` | MNIST, class-conditional | iMF, DiT-B/4 |

The clean-only baseline of any config is `data.keep_noisy=false`.

## Training

```sh
python -m scripts.train --config configs/cifar10.yaml slug=demo seed=42
```

- **Overrides:** any config value as a dotted `key=value`, e.g. `train.steps=20000`.
- **Corruption:** a clean fraction plus noise ops (`src/nrfm/corrupt.py`), e.g.
  `corruption="{clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 1.0}]}"`.
- **Outputs:** runs live in `$NRFM_OUT/<slug>/<run_id>/` and metrics append to `runs/<slug>.jsonl`. Rerunning a command
  resumes it.
- **Several GPUs:** launch with `python -m torch.distributed.run --nproc_per_node=<n> -m scripts.train ...`.
  `train.batch_size` is the global batch.
- **Slurm:** `sbatch --export=ALL,CMD="python -m scripts.train ..." scripts/train.sbatch`.

## Eval

```sh
python -m scripts.eval.eval <run_dir> --steps 1 2                           # score a checkpoint
python -m scripts.eval.final_eval <run_dir>                                 # final metrics, EMA weights
python -m scripts.sample <run_dir> --n 10000 --steps 1 --omega 1.0 --seed 0 # sample
python -m pytest                                                            # tests
```

## Unknown noise levels

Estimate each noisy sample's σ from the clean subset, then train on the estimates:

```sh
C='corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}'
python -m scripts.estimate_sigma labels.pt --config configs/noise_robust_imf.yaml slug=demo seed=42 "$C"
python -m scripts.train --config configs/noise_robust_imf.yaml slug=demo seed=42 "$C" data.sigma_hat=labels.pt
```

## Results

CIFAR-10 with 10% clean images and the rest noised at σ = 0.5, one-step FID (lower is better):

| training data | FID |
|---|---|
| clean subset only | 8.46 |
| noise-robust (ours) | 5.92 |

Reproduce with `python -m scripts.train --config configs/cifar10.yaml slug=demo seed=42`, then
`python -m scripts.eval.final_eval <run_dir>`.

## Layout

```
configs/   experiment configs
src/nrfm/  datasets, corruption, models, objectives, sampling, metrics, training loop
scripts/   train, sample, prepare_data, estimate_sigma, build_dataset, train.sbatch for Slurm, eval/ for
           evaluation, tools/ for one-off utilities (import_imf, omni_classifier)
tests/     pytest suite
docs/      project page
```

## Citation

[Paper (PDF)](docs/static/pdfs/noise-robust-flowmaps.pdf)

```bibtex
@misc{kang2026noiserobustflowmaps,
  title  = {Noise-Robust Flow Maps},
  author = {Kang, Eddy},
  year   = {2026},
  url    = {https://eddykang.com/noise-robust-flowmaps}
}
```
