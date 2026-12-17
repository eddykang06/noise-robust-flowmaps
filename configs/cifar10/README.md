# CIFAR-10: when the Gaussian assumption fails

The flow map is MeanFlow (Geng et al. 2025) with its CIFAR-10 U-Net and recipe, trained with this
repo's noise-robust target (`src/nrfm/objectives/noise_robust_mf.py`): a noisy sample y = x + σ·η is used only at path
times t > σ/(1+σ) + 0.05, with a target whose conditional mean is the clean one only when η is Gaussian with the σ it is told. The loss
keeps MeanFlow's adaptive weighting (`norm_p` 0.75), so its optimum is a loss-weighted mean rather than that conditional mean
(see "Where the settings come from"). These runs test what happens when the
assumption fails: noise of the wrong shape (runs 6–7), then a corruption that is not noise at all
(blur, runs 8–10). Every non-Gaussian run has a Gaussian control that differs from it in exactly one
thing; `tests/test_cifar10.py` checks those differences in the configs.

Shared by every run: the CIFAR-10 train split in [-1, 1], one fixed class-stratified split (500 clean
images per class, seed 42, `$NRFM_DATA/cifar10/splits/clean0.10-seed42.json`), every corruption
applied once and stored (float32, not clipped, under `$NRFM_DATA/cifar10/observed/<fingerprint>/` with
a `manifest.json`), the same model, objective, optimizer, budget and sampler, and FID-50K against the
clean train split's Inception statistics at 1, 2 and 4 steps (`final_eval`; the test split's FID is
recorded as `fid_test`). Augmentation is MeanFlow's for clean images (horizontal flips and EDM's
scaling/anisotropy/translation pipe, p = 0.12, labels conditioning the network); corrupted images get
only the horizontal flips, which permute pixels and so leave their stored noise exactly as it is.

## Runs

| # | config (`configs/cifar10/`) and slug `cifar10_<name>` | training data (90% part) | level passed | compare with |
|---|---|---|---|---|
| 1 | `clean10_only` | dropped: the 5,000 clean images only | — | every corrupted run |
| 2 | `clean100` | all 50,000 images clean | 0 | every run |
| 3 | `clean10_gauss-std0.25_known` | + Gaussian, std 0.25 | 0.25 | 1, 2, 4, 5 |
| 4 | `clean10_gauss-std0.50_known` | + Gaussian, std 0.50 | 0.50 | 1, 2, 3, 5; control of 6, 7 |
| 5 | `clean10_gauss-std0.75_known` | + Gaussian, std 0.75 | 0.75 | 1, 2, 3, 4 |
| 6 | `clean10_laplace-std0.50_as-gauss` | + Laplace, std 0.50 (scale 0.50/√2) | 0.50 | 4 (only the distribution differs) |
| 7 | `clean10_uniform-std0.50_as-gauss` | + uniform, std 0.50 (±0.50·√3) | 0.50 | 4 (only the distribution differs) |
| 8 | `clean10_blur0.8_naive` | Gaussian blur, 0.8 px, 7×7 kernel | 0 (as clean) | 1, 9 |
| 9 | `clean10_blur0.8_omni` | blur 0.8 px + Gaussian at the classifier's per-image level | that level | 10 (only the blur differs), 1, 8 |
| 10 | `clean10_noblur-gauss-omnilevels_twin` | clean originals + the same levels and the same noise draws as 9 | that level | 9 |

All ten runs draw their minibatches the original way (no `train.sampling` key: images uniform, times drawn by the
objective, noisy samples masked below their level). Runs 9 and 10 were configured time-first on December 8 and put back
before run 9 ran (user decision, December 9), so 9 compares with 1, 4 and 8 on the sampling too, and 10 differs from 9
only in the blur. Time-first and rejection sampling (`train.sampling: time_first`, `rejection`) are tried as variants of
run 4, below, and the rejection variant has a time-matched clean control (`data.phantom_noisy`, below).

How the controls are matched:
- **Noise draws.** Every additive op has `seed: 42`. Image i's noise comes from its own generator,
  seeded by (42, i), as the quantile transform of one set of uniforms. So runs 3–5 add the same η
  at different scales. Runs 6 and 7 apply the Laplace and uniform quantiles to the same uniforms as
  run 4, so they differ from run 4 only in the noise distribution. Run 10 adds exactly run 9's noise.
- **Blur.** σ_px = 0.8, a normalised 7×7 kernel (2⌈3·0.8⌉+1, covering ±3.75σ, so 0.02% of the
  Gaussian's mass falls outside it), reflect padding, applied separably (`src/nrfm/corrupt.py: blur`).
- **Run 1** is run 4's config with `data.keep_noisy: false`. It trains on exactly the 5,000 clean
  images of the shared split.
- **Run 8** trains the blurred images at σ = 0 (as clean). **Run 9** trains blurred + noise at the
  annotated σ as if Gaussian (`objective.nongaussian: as_gaussian`). All runs set this option; it
  only matters where blur is present (without it, the objective refuses blurred samples).

## Improved MeanFlow on clean data (`clean100_imf.yaml`)

Run 2 again with Improved MeanFlow (iMF; Geng et al. 2025, arXiv 2512.02012) in place of MeanFlow: iMF's
network, objective and optimizer, from its official code (github.com/Lyy-iiis/imeanflow, commit bf60cd7,
`configs/default.py` and the iMF-B/2 `configs/train_config.yml`), with plain squared error (`norm_p` 0) instead
of iMF's adaptive weight (1.0; user decision). Every image is clean and the objective is plain iMF
(`src/nrfm/objectives/imf.py`), so no sample is masked or reweighted: each sample's loss enters the batch mean
with weight 1 (`tests/test_cifar10.py` checks this and every value below). Data, sampler, budget and
evaluation are run 2's, except FID-10k every 5k steps instead of 10k.

| setting | value | source |
|---|---|---|
| model | iMF-B/2 (`imfDiT_B_2`, vendored unchanged): patch 2 on 32×32×3 pixels (256 tokens, as iMF's 32×32×4 latents), width 768, 12 heads, 4 shared + 8 u-head + 8 v-head blocks, in-context tokens, 144.8M parameters with the v-head; unconditional (null class only) | iMF; pixels and unconditional: CIFAR-10 |
| objective | u through the compound V = u + (t−r)·sg(du/dt), du/dt by JVP along the v-head's velocity; V and v regressed onto e − x; ω = 1, interval [0, 1] | iMF `imf.py` at ω = 1 |
| (t, r) | logit-normal(−0.4, 1.0), r = t for half of each batch | iMF |
| loss weight | none (`norm_p` 0, `norm_eps` 0.01 inert) | user decision; iMF uses 1.0 |
| optimizer | Adam (0.9, 0.95), lr 1e-4, no weight decay; linear warm-up over 10 epochs (480 steps of 48 per epoch), then constant | iMF |
| batch, budget | 1024 global (128 per GPU), 80k steps | iMF's batch; run 2's budget |
| EMA | 0.9999, one, every step | iMF |
| augmentation | none | iMF (its `LatentDataset` takes `use_flip` but never flips) |
| precision | fp32 with TF32 matmuls, `torch.compile` of the loss (41 GiB per GPU at 128; eager: ~118 GiB, does not fit in 96 GB) | iMF: fp32; TF32 and compilation as run 2 (compiled and eager losses agree to 8e-8) |

iMF publishes only class-conditional ImageNet 256; nothing here is tuned for CIFAR-10. Early FIDs are
dominated by the EMA's initial weights (their share is 0.9999^step: 61% at 5k, 5% at 30k, 2% at 40k).
An earlier iMF attempt (December 3: patch 4, class-conditional with guidance, batch 256, `norm_p` 0, run
under `runs/aborted-imf-2026-12-03/`) was stopped at 15k steps with EMA FID-10k ~400.

## Run 4 with a weaker adaptive weight (`clean10_gauss-std0.50_known_normp0.5.yaml`)

Run 4 again with MeanFlow's loss weight 1/sg(err + 1e-3)^p at p = 0.5 instead of 0.75 (user decision, December 8),
nothing else changed (`tests/test_cifar10.py` checks that the two configs differ only in `norm_p` and the slug). A
smaller p sits between run 4 and the unbiased plain squared error (p = 0), which diverged in the first campaign.
Slug `cifar10_clean10_gauss-std0.50_known_normp0.5`; launched alone with
`bash configs/cifar10/run_all.sh clean10_gauss-std0.50_known_normp0.5`, logging to `logs/cifar10/` like the campaign's runs.
It runs on the 6 free GPUs of an 8 × RTX A6000 (48 GB) machine (`CUDA_VISIBLE_DEVICES=0,1,2,5,6,7 NGPU=6`, via
`logs/launch_normp05_6gpu.sh`): the global batch of 1024 is unchanged, split 171/171/171/171/170/170 over the ranks, each
rank's gradient weighted by its share (`src/nrfm/training.py`), so the update is the same global-batch mean as on 8 ranks.

## Run 4 naive: the level passed 0 (`clean10_gauss-std0.50_naive.yaml`)

Run 4 again with the noisy images trained as clean (`data.as_clean: true`, `src/nrfm/training.py`; user decision, December
9): the stored training set is run 4's (same fingerprint, same images, same noise), but before training every level
is set to 0, so the objective applies no noise-robust correction and masks nothing, and the noisy images are flagged
non-Gaussian so they keep the corrupted images' flips-only augmentation (as run 8's blurred images, which also train at
level 0). The minibatch stream is the original one (no `train.sampling` key: images uniform, times drawn by the
objective), not time-first. Nothing else changes (`tests/test_cifar10.py` checks that the two configs differ only in that
key and the slug). Slug `cifar10_clean10_gauss-std0.50_naive`; launched alone with
`bash configs/cifar10/run_all.sh clean10_gauss-std0.50_naive` on rosetta15 (8 × A100 40 GB), December 9.
Without the key nothing changes for the other configs; the key is left out of the dataset fingerprint, the stored
set's checks and `final_eval`'s references, which describe the data as built.

## Run 4 with time-first sampling (`clean10_gauss-std0.50_known_timefirst.yaml`)

Run 4 again with the minibatches drawn time-first (`train.sampling: time_first`, `src/nrfm/data.py`; user decision, December
8), nothing else changed (`tests/test_cifar10.py` checks that the two configs differ only in that key and the slug). Slug
`cifar10_clean10_gauss-std0.50_known_timefirst`; launched alone with
`bash configs/cifar10/run_all.sh clean10_gauss-std0.50_known_timefirst`. Not launched yet.

Why: with uniform image sampling (every other run), the objective draws each sample's (t, r) after the image is
chosen and masks a noisy image that drew a t below its level, σ/(1+σ) + 0.05 = 0.383 at σ 0.5. Under MeanFlow's
sampler, t = max of two logit-normal(−2, 2) draws is below 0.383 with probability 0.61, so 0.9 × 0.61 = 55% of every
batch is masked: run 4's logs show `valid` ≈ 0.45 (a clean-only run shows 1.0). The part of the path below the
threshold, where only clean images teach, then sees ~10% of a batch (the clean images that landed there), about ten
times fewer examples per step than in run 1, which may be why run 4 trails run 1.

Time-first sampling, Ambient Omni's remedy (`pixel-diffusion/torch_utils/misc.py` `InfiniteSampler`: it draws the
noise level first, then walks its shuffled dataset and yields the first image allowed at that level): each slot of a
batch draws its (t, r) from the objective's own time sampler, unchanged, then takes the next image of a shuffled pass
over the dataset that is admissible at t (a clean image, or a noisy one with t above its level plus the margin; an
image the walk passes over because t forbids it waits for the next pass). Every slot is a usable pair (`valid` is 1),
the time distribution is MeanFlow's, and at each t the image is uniform over those admissible at it: below 0.383 the
batch is all clean images, above it all 50,000 take part. The sampler works from per-image levels (runs 9 and 10),
runs one instance per rank (seed + rank) and checkpoints its state (its generator, the pass's seed and position), so
a run resumes bitwise. Nothing changes for the other configs: without the key the stream is the old one. Runs 9 and 10
also use it (their configs carry the key). The sampler walks the dataset in Python, about 1/P(admissible) visits per
slot, so ~1,000 list lookups per step at 10% clean: well under a millisecond against MeanFlow's 0.6 s step.

After run 1 (December 8, `logs/chain_classifier_9_10.sh`): the classifier, annotation and run-9/10 datasets, then runs
9 and 10, through `run_all.sh classifier clean10_blur0.8_omni clean10_noblur-gauss-omnilevels_twin`, with a 6 GiB
hold on every GPU standing throughout so none is left unclaimed while the classifier and the evaluations use one.

## Run 4 with rejection sampling (`clean10_gauss-std0.50_known_rejection.yaml`)

Run 4 again with the minibatches drawn by rejection (`train.sampling: rejection`, `src/nrfm/data.py` `RejectionSampler`; user
decision, December 9), nothing else changed (`tests/test_cifar10_campaign.py` checks that the two configs differ only in that key
and the slug). Slug `cifar10_clean10_gauss-std0.50_known_rejection`; queued on rosetta24 behind run 9 with
`logs/cifar10/queue_rejection.sh`, which runs `bash configs/cifar10/run_all.sh clean10_gauss-std0.50_known_rejection` once
run 9's driver exits (user decision, December 9; about ten hours sooner than behind the naive variant). The earlier chain
on rosetta15 (`logs/chain_rejection.sh`, pid 3406290, behind the naive variant) must be killed so the run is not trained
twice: `run_all.sh` skips a run only once campaign.log has its `done` line.

Why: run 4's stream draws the image first and the objective its (t, r) after, and masks the pairs a noisy image does not
admit, so ~55% of every batch is lost after the forward pass (`valid` ≈ 0.45, above). The time-first variant fills the
batch by changing what is drawn: the time distribution stays MeanFlow's and the image is conditioned on t. This variant
keeps the original draw (image uniform, then the objective's (t, r), unchanged) and simply discards an inadmissible pair
before the forward pass, drawing the slot's image and times again until the pair is admissible. Each slot's (image, t, r)
then follows exactly the law of the pairs run 4's masked loss keeps (the original law conditioned on admissibility), but
the batch is full: 1,024 trained samples per step instead of ~460, and the loss is their plain adaptive-weighted mean
rather than that mean scaled by the kept fraction. Compared with time-first, the times are tilted towards those more
images admit (below 0.383 only clean images can be kept, so that part of the path gets 0.1·0.61/(0.1 + 0.9·0.39) ≈ 13% of
the slots instead of 61%) and clean images are drawn more often than their 10% share. The sampler redraws the pending
slots of a batch in rounds (the time sampler is called with the batch size every round, so iMF's flow-matching prefix
keeps its place), about log(128)/log(1/0.55) ≈ 8 rounds of 128 CPU draws per rank per step, runs one instance per rank
(seed + rank) and checkpoints its generator, so a run resumes bitwise. Without the key nothing changes for the other
configs.

## Run 5 with rejection sampling (`clean10_gauss-std0.75_known_rejection.yaml`)

Run 5 (Gaussian, std 0.75) again with `train.sampling: rejection`, exactly as run 4's rejection variant above (user
decision, December 10); nothing else changed (`tests/test_cifar10_campaign.py` checks that it differs from run 5 only in that key
and the slug, and from run 4's rejection variant only in sigma and the slug). At σ 0.75 the noisy images are admissible
only above t = 0.75/1.75 + 0.05 = 0.479, so the original stream masks even more of each batch than at σ 0.5. Slug
`cifar10_clean10_gauss-std0.75_known_rejection`; launched on rosetta24 on December 10 at 13:40 with
`bash configs/cifar10/run_all.sh clean10_gauss-std0.75_known_rejection` (user decision), on all 8 GPUs while run 4's
rejection variant finished its FID and the diversity tests ran on the same GPUs (`scripts/queue_cifar10_diversity.py
--start-now`, one task per GPU; figures by `scripts/cifar10_diversity.py --mode finalize` and `scripts/cifar10_figures.py`,
into `runs/diversity/cifar10/` and `runs/figures/cifar10/`). Sharing the GPUs slows its first hours.

## Time-matched clean control of the rejection variant (`clean10_timematch-gauss-std0.50.yaml`)

Run 4's rejection variant trains the 5,000 clean images and the 45,000 noisy ones at the times rejection sampling
keeps; run 1 trains the clean images alone at MeanFlow's time distribution. The two differ in both the images and the
times, so this control ("phantom noisy" sampling, `data.phantom_noisy: true`, user decision, December 10) trains the
5,000 clean images alone at exactly the rejection variant's distribution of (t, r), and nothing else changes
(`tests/test_cifar10_campaign.py` checks that the two configs differ only in that key and the slug). Against the rejection
variant it isolates the effect of the noisy images; against run 1, the effect of the time distribution.

How: the training set's levels and flags are computed as `src/nrfm/corrupt.py` would assign them (`levels`: the same
split, 10% clean and 90% at σ 0.5), but no noise is drawn, added or loaded, and the stored set's `x.npy` is never
opened (its `sigma.npy` is checked against the computed levels). The rejection sampler is then built on those levels
with the same seed, so its stream of (image, t, r) and its accept/redraw decisions are bitwise the rejection variant's
(`scripts/check_phantom_times.py`, below). A thin wrapper (`src/nrfm/data.py` `PhantomNoisy`) swaps every slot whose image is
flagged noisy for a uniformly random one of the 5,000 clean images and keeps the slot's t and r; the swap draws from its
own generator, so the wrapped sampler's stream is untouched, and both states are checkpointed (resume is bitwise).
The stream indexes the clean rows alone, so no noisy row can reach a minibatch (asserted). Every sample is then clean:
σ 0, no noise added, no noise-robust correction, `valid` 1, and the clean images' full augmentation (flips and EDM's pipe).
The key is left out of the dataset fingerprint, like `keep_noisy` and `as_clean`, and refused with either of them or
with uniform sampling (there the objective draws the times after the forward pass and masks by the image's level, which
a clean image has none of). Without the key nothing changes for the other configs.

`python -m scripts.check_phantom_times` (CPU, ~2 minutes) draws 1,000,000 samples from both streams as training builds
them (rank 0, 128 per rank) and prints the share of t below the threshold 0.383, the mean and quantiles of t and t − r,
the share of r = t and the largest gap between the two cumulative distributions of t (bitwise identical on December 10:
all gaps 0; between two seeds of the noisy run the gap is ~0.0016), and for the control that 100% of its samples are at
σ 0 and every slot is valid. Slug `cifar10_clean10_timematch-gauss-std0.50`; launched alone with
`bash configs/cifar10/run_all.sh clean10_timematch-gauss-std0.50` (8 GPUs, as every run). Not launched yet.

## Classifier for runs 9 and 10 (`classifier_blur0.8.yaml`)

The classifier separates clean 10% from blurred 90% (run 8's stored training set), sampled 50/50.
Each input is moved along the flow path, z_t = (1−t)x + t·e, at a t drawn as the objective draws it,
and t is an input to the classifier. The network is the encoder half of the flow map's U-Net (its time
mapping with t, h = 0, and all encoder blocks: Ambient Omni's "Half-UNet", 19.8M parameters), the last
feature map average-pooled to one logit. Annotation sweeps t upward from 0 in steps of 0.005 up to 0.99 (σ = t/(1−t), up to 99). It
averages the "clean" probability over 4 noise draws and assigns the first level whose average exceeds
0.45. Images that never cross get σ = 99 and are counted. The annotate step writes the levels file
(`$NRFM_DATA/cifar10/levels/blur0.8_omni-tau0.45.pt`), its histogram (`.png`) and a summary (`.json`:
mean, quantiles, histogram, count never crossed). Ambient Omni reports a mean of 1.93 for this blur
width.

## Commands, in order

The whole campaign, on all GPUs of one machine: each run data-parallel over every GPU, one run after
the other, FID-50K after each, in the order `clean100_imf`, 2, 4, 6, 7, then the classifier and annotation (alone on
one GPU: sharing a GPU with a data-parallel run slowed every rank ~2.5×) and the run-9/10 datasets,
then 9, 10, 1, 3, 5, 8 (`ORDER` in the script; `clean100_imf` was put first on December 7, after runs 2, 4
and 6 had finished, interrupting run 7). Rerunning resumes and skips runs with a `done` line in
`campaign.log`; logs are in `logs/cifar10/`:

```sh
bash configs/cifar10/run_all.sh
```

Measured on 8 × RTX PRO 6000 Blackwell (TF32, compiled): about 0.64 s per step at 128 per GPU
(~1,650 images/s; larger per-GPU batches are no faster), so about 14–15 hours per run with its
evaluations and about 6 days for all ten. MeanFlow's full budget (800k steps) would be ~5.7 days per
run. The steps it runs, one by one:

Set `NRFM_OUT` (run directories) and optionally `NRFM_DATA` (default `data/` in the repo). Run from
the repo root. On Slurm, wrap any line in `sbatch --export=ALL,CMD="<line>" scripts/train.sbatch`
after adapting its partition, environment and memory (`--mem` of at least 8G) to your cluster.

```sh
# 0. Data (once)
python -m scripts.prepare_data cifar10            # download, train/test npz, split clean0.10-seed42
python -m scripts.prepare_data inception          # FID network
for c in clean100 clean10_only clean10_gauss-std0.25_known clean10_gauss-std0.50_known \
         clean10_gauss-std0.75_known clean10_laplace-std0.50_as-gauss clean10_uniform-std0.50_as-gauss \
         clean10_blur0.8_naive; do
  python -m scripts.build_dataset --config configs/cifar10/$c.yaml   # store + checks.json + grid.png
done

# 1. Classifier and annotation (before runs 9 and 10)
python -m scripts.tools.omni_classifier train    --config configs/cifar10/classifier_blur0.8.yaml
python -m scripts.tools.omni_classifier annotate --config configs/cifar10/classifier_blur0.8.yaml
python -m scripts.build_dataset --config configs/cifar10/clean10_blur0.8_omni.yaml
python -m scripts.build_dataset --config configs/cifar10/clean10_noblur-gauss-omnilevels_twin.yaml

# 2. Training, then FID-50K at 1, 2, 4 steps (per run; runs 1-8 need no classifier)
torchrun --standalone --nproc_per_node=8 -m scripts.train --config configs/cifar10/<config>.yaml
python -m scripts.eval.final_eval configs/cifar10/<config>.yaml   # one GPU
```

Records go to `runs/<slug>.jsonl`. Checkpoints go to `$NRFM_OUT/<slug>/<run_id>/`. Rerunning a command
resumes it. A rebuilt levels file is refused by the stored datasets built from the old one (delete
`observed/<fingerprint>/`), and a run already trained on old levels keeps its run id: start it in a
fresh `NRFM_OUT` or delete its directory.

## Where the settings come from

| setting | value | source |
|---|---|---|
| model | MeanFlow's CIFAR-10 U-Net (EDM SongUNet, NCSN++ form, t and h embeddings), 55.9M parameters, dropout 0.2, unconditional | MF: py-meanflow `models/model_configs.py`, `models/unet.py` (vendored unchanged, `src/nrfm/models/meanflow/`) |
| (t, r) sampler | v0: t, r ~ logit-normal(−2, 2), t ≥ r, r ≠ t for 75% | MF paper; `scripts/cifar10_v0.sh` |
| loss | MeanFlow's u-target by JVP along (v̂, 1, 0), squared error summed over pixels, adaptively weighted per image | MF `models/meanflow.py`, with the ambient v̂ |
| norm_p, norm_eps | 0.75, 1e-3: weight 1/sg(err + 1e-3)^0.75 | MF (`cifar10_v0.sh`); user decision after p = 0 diverged (below). With p > 0 the noisy samples' optimum is a loss-weighted mean, so the ambient target is no longer exactly unbiased, and noisy samples (larger errors) weigh less than clean ones. This robust weighting may also soften the heavy-tailed noise of run 6 |
| t_margin | 0.05 | this repo |
| optimizer | Adam (0.9, 0.999), lr 6e-4, no weight decay, 10k-step linear warm-up then constant | MF |
| batch | 1024 global, 128 per GPU on 8 GPUs (data-parallel, `src/nrfm/training.py`) | MF (8 × 128) |
| budget | 80,000 steps × 1024 = 81.9M images (1,638 epochs) | user decision: 1/10 of MF's 800k iterations |
| EMA | 0.9999 | MF code's primary EMA; the paper's 0.99995 would average over a quarter of this shorter run |
| precision, compilation | fp32 with TF32 matmuls/convolutions, `torch.compile`, cuDNN autotuning (not bitwise reproducible) | MF (`set_float32_matmul_precision('high')`, compiled train step) |
| augmentation | clean: x-flip 1/2 + EDM pipe (p 0.12, xflip, scale, aniso, translate; no yflip, no rotation); corrupted: flips only | MF `train_loop.py`, `data_transform.py`; corrupted: user decision |
| sampling | z_r = z_t − (t−r)·u(z_t, t, t−r) on a uniform grid, 1/2/4 steps | MF's 1-step sampler, extended to k steps |
| FID | 50,000 samples vs clean train split, Inception (StyleGAN2-ADA TorchScript) | brief; MF and Ambient Omni use the clean train set |
| classifier: images, batch, warm-up, EMA | 5M, 256, 1,953 steps, 0.999; optimizer lr and β as the flow map | **guesses** (5M: Omni's smallest ablation; EMA: this repo's σ estimator) |
| annotation: threshold, draws, grid | 0.45, 4, t step 0.005 to 0.99 | 0.45: Omni and the brief; 4 draws: Omni's `annotate.py` default; grid: **guess** |

Earlier configs used improved MeanFlow (iMF: DiT-B/4, iMF's ablation recipe); the user switched to
MeanFlow after a 15k-step clean run reached only FID ~400 (EMA) / ~220 (raw weights). The first MeanFlow
campaign (December 4–5) used plain squared error (`norm_p` 0) to keep the noise-robust target unbiased: run 2
reached FID-10k 85 at 40k steps and then degraded to 290 by 60k, and run 4 reached 87 at 50k and ended at
FID-50K 418. The corrupted-MNIST studies had found adaptive weighting decisive (MNIST-feature Fréchet 55.5
→ 14.1 on clean data), so the campaign restarted with MeanFlow's `norm_p` 0.75; the aborted runs are kept
under `runs/aborted-normp0-2026-12-05/` and their logs under `logs/cifar10-aborted-normp0-2026-12-05/`.
