<h1 align="center">Noise-Robust Flow Maps</h1>

<p align="center"><img src="docs/static/images/method.png" alt="Method: (a) a noisy sample y lies on the interpolant at t_sigma and is renoised to tilde x_t; (b) the flow map sends tilde x_t to the end of its ODE trajectory" width="100%"></p>

Noise-robust flow maps train on corrupted data and learn to generate clean samples in few steps. The flow map is
MeanFlow (MF; Geng et al., 2025), the default, or improved MeanFlow (iMF), chosen by config, with exact noise-robust training
according to (Daras et al., 2024). Each noisy sample supervises only times above its noise level, through an unbiased
estimate of the conditional velocity.

Project page: <https://eddykang06.github.io/noise-robust-flowmaps>

## Setup

```sh
git clone https://github.com/eddykang06/noise-robust-flowmaps.git && cd noise-robust-flowmaps
conda create -n nrfm python=3.11 && conda activate nrfm
pip install -r requirements.txt
pip install -e .            # the `nrfm` package (src/nrfm)
export NRFM_OUT=/path/to/runs     # run outputs
export NRFM_DATA=/path/to/data    # datasets and metric networks (default: data/)
```

Prepare data once (the spiral needs none):

```sh
python -m scripts.prepare_data inception                        # Inception network for FID
python -m scripts.prepare_data imagenet-download                # ImageNet VAE latents, 41 GB
python -m scripts.prepare_data imagenet-assemble --split train  # then --split val
python -m scripts.prepare_data fmd                              # FMD microscopy, 6.3 GB
python -m scripts.prepare_data mnist                            # MNIST and its metric classifier
```

## Configs

| config | data | method |
|---|---|---|
| `configs/imf.yaml` | two-armed spiral in 64-D | iMF |
| `configs/noise_robust_imf.yaml` | two-armed spiral in 64-D | noise-robust iMF |
| `configs/fmd.yaml` | FMD fluorescence microscopy (real noise) | noise-robust iMF |
| `configs/imagenet.yaml` | ImageNet 256 latents, class-conditional | iMF, DiT-B/2 |
| `configs/mnist.yaml` | MNIST, class-conditional | iMF, DiT-B/4 |
| `configs/cifar10.yaml` | CIFAR-10 pixels, 10% clean, unconditional; clean-only with `data.keep_noisy=false` | noise-robust MF (default), MeanFlow's CIFAR-10 U-Net |
| `configs/cifar10_imf.yaml` | the same data and corruption; Gaussian and non-Gaussian corruptions as overrides (its header) | noise-robust iMF, DiT-B/2 |

The flow map is two config sections: `model` and `objective`. MeanFlow (the default) is `mf_unet` with `noise_robust_mf`
(MeanFlow's CIFAR-10 recipe: py-meanflow's U-Net, vendored unchanged, its loss, (t, r) sampler and EDM augmentation;
`src/nrfm/objectives/noise_robust_mf.py`); iMF is an `imfDiT_*` with `noise_robust_imf` (or `imf` on clean data). Both
use the noise-robust target of `src/nrfm/objectives/noise_robust.py`; data, corruption, training, sampling and
evaluation are shared. Override any value with a dotted `key=value`, e.g. `train.steps=20000`. Corruption is `clean_frac`
plus ordered `ops` (`src/nrfm/corrupt.py`), e.g.
`corruption="{clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 1.0}]}"`. For any dataset:
`additive` noise is `gaussian`, `uniform` or `laplace` (std `sigma`; recorded as Gaussian of that std),
at a fixed `sigma`, `var_max` (σ² ~ U[0, var_max] per sample) or `levels` (a per-sample σ file); with
`seed`, sample i's noise is keyed by (seed, i), so settings with one seed share each sample's draw.
`blur` (`sigma_px`) blurs pixel-space images and marks them non-Gaussian (`objective.nongaussian`).
`split` fixes which samples stay clean (a file from `src/nrfm/corrupt.py: save_split`, class-stratified).
x-prediction (pixel-space models, as in pixel MeanFlow and JiT): `model.prediction=x` makes the network's heads
estimate the clean image, with u = (z - x_u)/t and v = (z - x_v)/t (`src/nrfm/models/__init__.py`); off by default.
Several GPUs: launch `scripts.train` with `python -m torch.distributed.run --nproc_per_node=<n>`;
`train.batch_size` is the global batch.
ImageNet follows iMF exactly: SD-VAE latents, per-channel normalization, no flips.

## Usage

```sh
python -m scripts.train --config configs/noise_robust_imf.yaml slug=demo seed=42 \
  corruption="{clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 1.0}]}"
python -m scripts.eval.eval <run_dir> --steps 1 2            # rescore a checkpoint
python -m scripts.eval.final_eval <run_dir>                  # FID-50K and the rest, iMF protocol
python -m scripts.sample <run_dir> --n 10000 --steps 1 --seed 0
python -m pytest
```

Runs live in `$NRFM_OUT/<slug>/<run_id>/`; metrics append to `runs/<slug>.jsonl`; rerunning a
command resumes it. On Slurm, `scripts/train.sbatch` runs any command as one GPU job:
`sbatch --export=ALL,CMD="python -m scripts.train ..." scripts/train.sbatch`.

## Unknown noise levels

Estimate each noisy sample's σ from the clean subset, then train on the estimates (same data,
corruption and seed for both; the labels file is fingerprinted):

```sh
C='corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}'
python -m scripts.estimate_sigma labels.pt --config configs/noise_robust_imf.yaml slug=demo seed=42 "$C"
python -m scripts.train --config configs/noise_robust_imf.yaml slug=demo seed=42 "$C" data.sigma_hat=labels.pt
```

## Layout

```
configs/   experiment configs
src/nrfm/  the package: datasets, corruption, models, objectives, sampling, metrics, training loop
scripts/   entry points: train, sample, prepare_data, estimate_sigma, build_dataset, Slurm template;
           scripts/eval/ (eval, final_eval, nn_similarity, nn_plot, plot), scripts/tools/ (import_imf, omni_classifier)
tests/     pytest suite; tests/reference holds upstream iMF reference outputs, tests/meanflow_upstream.sha256 MeanFlow's
```
