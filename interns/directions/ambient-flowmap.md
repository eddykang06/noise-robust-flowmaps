---
status: active
---

## ambient-flowmap

**Question.** Can we learn a flow map that learns from noisy data and learns to generate clean samples?

**Mechanism.** The instantiation of the flow map will be mean flow, and the noisy learning framework will be ambient diffusion (for now). These are the lowest-hanging fruit, but we hope to contribute more novel methods.

**Synthetic setup.** Our synthetic data setup consists of two target 2D distribution: 1) 2-armed spiral, 2) checkerboard. I want to setup a couple different corruption schemes for our training data. The  axes of variation are:
1. Type of corruption: Gaussian or non-Gaussian (e.g. masking)
2. Strength of corruption:

**First experiment.** Directly port ambient training to MeanFlow. 

We will use training data from the 2-armed spiral distribution. For the data with Gaussian corruption, 33% of the data will be clean. The remaining 66% will randomly sample a variance $\sigma^2 \in [0,1]$ and add corresponding Gaussian noise to the clean training point. 

For the non-Gaussian corruption, we will keep 33% clean data. The $remaining 66% $ will randomly sample a variance $\sigma^2 \in [0,1]$ and add corresponding Uniform noise to the clean training point. 

We can sweep the following directions as a first pass.
	1. iMF; standard iMF training (no noise adjustment); clean data (all training points clean)
	2. iMF; standard iMF training (no noise adjustment); Gaussian corruption
	3. iMF; ambient training; noisy data; Gaussian corruption
	4. iMF; ambient training: noisy data; non-Gaussian corruption
	5. iMF; standard iMF training (no noise adjustment); non-Gaussian corruption

Each arm: three seeds (42, 43, 44); 50k training steps; W2 at 1 and 2 sampling steps.


## Next: final-evaluation metric set (human, 2026-12-10)

The Hagen final evaluation reports, EMA weights only: FID, fd_openphenom, the spectral distance, energy distance on
pixels only (no energy on Inception or other features), and the nearest-neighbour memorization check. Drop
precision_recall. One small PR to main: (1) configs/hagen.yaml final_eval.metrics accordingly; (2) energy_distance
computes the pixel version only (or a pixel-only metric name; the simplest that keeps run ids and old records
readable); (3) nn_references keeps only the clean training tiles before encoding them (it currently encodes every
training tile in 8 symmetries, about 237k DINOv2 passes, then filters); (4) the spectral distance as an official FINAL
metric: clip to [-1, 1], subtract each image's mean, 2D Hann window, radially averaged power per integer radius,
averaged over the set, 20 log-spaced bands over 1-127 cycles per tile, mean over bands of |log10 P_gen - log10 P_real|
against the reference view; matches the lead's script within float tolerance on the saved sweep samples. Tests for
each; suites pass; the human merges. Not urgent: after the memorization baseline.

## Now: 10k-sample final evaluation of runs 2 and 3 (human, 2026-12-10)

EMA weights only (human, 2026-12-10): every evaluation, this one and all later ones, uses the EMA weights; never the
online weights.

Runs 2 and 3, 100k EMA, main's code: final_eval with final_eval.n_samples=10000, sampling seed 42, NFE 1/2/4/8, against
all 7,651 clean test tiles; metrics fid, energy_distance and fd_openphenom (no precision_recall, no nn_similarity: the
memorization check stays at 1,024 x 3 with its matched real-data baseline). Save the samples (Modal volume) so the
spectral metric can be computed on the same sets. Append the records; report one table. The existing 3 x 1,024 runs stay
as the seed spread. Compute: one H100, about $3-5, inside the cap; check billing at the end.

## Now: real-data baseline for the memorization check (human, 2026-12-10)

Exactly the final evaluation's nn_similarity setup (DINOv2 features, the same reference set: the 3,414 tiles of the 8
clean training fields in all 8 symmetries, the same crop and chunking, main's code), applied to real clean test tiles
instead of samples: 3 disjoint seeded sets of 1,024 kept clean test tiles (3,072 in total, mirroring 1,024 samples x 3
seeds). Save the per-tile nn_clean_similarity arrays as for final_eval, report median, p90, p99, max and the share above
0.95, append records, archive the arrays on HF under hagen-sweep/nn-baseline/. Compute: Modal, about $1, inside the cap.

## Now: OpenPhenom and DINOv2 Fréchet distances for the sweep (human, 2026-12-10)

Redirection (human, 2026-12-10): OpenPhenom only.
Integration checks before the PR (human: "rigorous", no errors), each a test in the suite:
- equivalence: the encoder equals the official MAEModel.predict at pinned revision, C = 1 (already shown on CPU; keep as a test
  with a small fixture, and check once on GPU);
- input mapping: model scale [-1, 1] -> the uint8 range OpenPhenom expects, exactly as the card specifies; clipping of
  out-of-range samples; channel dimension C = 1 at 256 x 256; a clear error for any other shape;
- determinism: the same tiles give identical features twice (and across batch sizes / chunking);
- Fréchet distance: matches a reference implementation on synthetic Gaussians with known FD; equals 0 for identical sets;
- end-to-end: scripts/eval/final_eval with configs/hagen.yaml and fd_openphenom in its metrics on a tiny synthetic
  Hagen fixture, on CPU and on the GPU suite: the record has fd_openphenom, the reference statistics are computed
  once and reused, nothing else in the record changes (Inception metrics bitwise identical to before);
- configs/hagen.yaml lists fd_openphenom in final_eval.metrics; existing run ids unchanged (final_eval is not in run_id);
- dependency: timm and the pinned revision in requirements; a clean error if the weights are missing.
Then the full CPU and GPU suites (sharded on Modal). Open the PR to main only when all pass; the human merges. Do not compute DINOv2 Fréchet distances, and leave fd_dinov2 out of
the PR (keep the code to what OpenPhenom needs).

Why: Inception (ImageNet) features fit fluorescence tiles poorly. Add two feature extractors to the final-evaluation
metrics: DINOv2 (already used for nearest neighbours) and OpenPhenom (Recursion's channel-agnostic MAE, ViT-S/16,
Hugging Face `recursionpharma/OpenPhenom`, non-commercial EULA: fine for academic use; a 1-channel 256 x 256 uint8 input
is a supported case per its model card; verify the preprocessing and the embedding it returns from the card and code,
and pin the revision).
Code (one PR to main, the human merges): an `openphenom` entry in the feature registry used by FID/final_eval
(`FEATURES`), fed the actin channel as C = 1 at native 256 x 256 in the model's uint8 range; a `dinov2` entry for
Fréchet distance if not already reusable; metric names fd_dinov2 and fd_openphenom; tests (shapes, determinism, the
uint8 mapping of the model scale [-1, 1]). Pin the dependency in requirements.
Validation first, on Modal (fixed now; the metric is used only if all hold, else report and stop):
(1) two disjoint random halves of the clean test tiles: FD near 0 relative to (3);
(2) clean test tiles with added Gaussian noise and with Gaussian blur at 3 strengths each: FD rises monotonically;
(3) the real noisy short-exposure test tiles vs the clean test tiles: FD clearly above (1).
Then compute fd_dinov2 and fd_openphenom for all 24 sweep evaluations (runs 2 and 3, NFE 1/2/4/8, seeds 42-44; the saved
1,024-sample sets on the volume, no resampling) against the same clean test tiles, plus the references (8 clean
training fields; real noisy tiles). Append records as for final_eval.
Compute: Modal, one GPU, about $1-2, inside the sweep's remaining cap. The check may run from the PR branch; records
used in the paper are recomputed from main after the merge if the code changed.

## Dropped: paired denoising evaluation of runs 2 and 3 (human, 2026-12-10)

Redirection (human): not part of the paper or presentation; no further work. The completed run (c767f0e) and its HF
archive stay as the record.

### Original spec

No training. Runs 2 and 3, 100k EMA weights, the sweep's calibration (8 clean fields, seed 42). Data: 1,024 seeded
test tile pairs: each kept test tile's short exposure (noisy, sigma = the calibration's, about 0.11 on the 2x2-averaged
256 view) and the same field and position's long exposure (clean, transformed as final_reference does). Test fields
only; nothing here reaches training or model selection.
Estimators, per run: with z = y / (1 + sigma) at t_sigma = sigma / (1 + sigma),
- flow-map jump: z -> t = 0 in 1, 2 and 4 steps (one step: x_hat = z - t_sigma * u(z, 0, t_sigma));
- posterior mean: x_hat = z - t_sigma * u(z, t_sigma, t_sigma) (r = t gives the instantaneous velocity).
Baseline: the noisy input y itself. Metrics against the long exposure: PSNR and SSIM per tile (data range 2, model
scale), mean +- SE over tiles; FID of each denoised set against the clean test tiles. Deterministic, so no sampling
seeds. Figure: 6 tiles chosen by the fixed seed (not by eye): noisy | run 2 jump | run 3 jump | run 2 posterior mean |
run 3 posterior mean | long exposure, each with a 64 x 64 crop at 3x. Code under research/experiments/ambient-flowmap/.
Compute: Modal, one GPU, within the sweep's remaining cap (about $2 expected), or O2 if a GPU starts within 1 h.
Report the table, the figure and the per-tile arrays (in the HF archive under hagen-sweep/denoise/).

## Now: Hagen four-run sweep (human, 2026-12-09)

Runs (seed 42, configs/hagen.yaml, 2 x 2-averaged 256 tiles, real noise sigma about 0.12; the same 8 clean fields,
10% of the 80, in every run):
1. naive: MeanFlow on all tiles, noisy treated as clean (O2);
2. clean-only: MeanFlow on the 8 clean fields (Modal);
3. noise-robust MeanFlow, known sigma (Modal);
4. noise-robust MeanFlow, sigma from the predictor trained on the 8 clean fields (Algorithm 2) (O2).
Training, identical for all: 100k steps, batch 64, lr 4e-4 (human), 10k warmup then constant, EMA 0.9999, adaptive
weight 0.75, dropout 0.2, train.dihedral, t_margin 0.05. Score every 10k (1 and 2 steps, off the training GPU).
Report the 100k result; never select a checkpoint by test metrics. Keep every 10k checkpoint so all runs can be
extended equally if the curves are still falling.
Calibration (human): fit the GAT's (a, b) and the global affine scaling on the 8 clean fields only, the same
fit for all four runs; no clean image of a noisy field is read for training or calibration.
Final evaluation (human: 1,024 samples): at 1, 2, 4 and 8 steps vs all clean test tiles: FID, energy distance
(pixels and Inception), precision/recall, DINOv2 nearest-neighbour similarity to each run's own training tiles,
residual noise (run 4's predictor applied to the generated tiles: sigma_hat per run), and 3 sampling seeds as the
one-seed noise floor. FID at 1,024 is compared only across these runs.
Kill criterion, fixed now: at 1 and 2 steps, run 3 beats runs 1 and 2 in FID or energy distance by more than 3x the
sampling-seed spread; otherwise the Hagen result is reported as negative.

Order:
1. Data loading (human: "be rigorous"). Measure on the H100: (i) real step time; (ii) compute-only step time with a
   fixed batch already on the GPU; (iii) time spent waiting on data per step (torch.profiler or CUDA-event timing),
   and GPU utilization. Loading is a bottleneck if (i) exceeds (ii) by more than 5%. If it is: keep the transformed
   fields on the GPU and crop, average and apply the dihedral symmetry there. A test shows the new path gives the
   same batches as the old one for the same seed (bitwise, or to float tolerance with the reason stated). Re-measure
   until (i) is within 5% of (ii). Report all three numbers before and after, and the container size you then use
   (4 CPUs / 32 GB if loading no longer needs more).
2. One PR to main for all code: the data path, a naive switch (noisy tiles with sigma 0), the clean-field
   calibration, sigma estimation on Hagen, the final-evaluation additions above, and the sweep settings in
   configs/hagen.yaml. Tests for each; CPU and GPU suites pass (GPU suite on Modal, about $0.7). The human merges.
2b. Compile the whole training step (human), as py-meanflow does, instead of only the loss: a train.compile
   option value or the default, whichever keeps the code simplest. Measure 300 steps on the H100 against the
   current 0.76 s/step, same container. Check equivalence: from the same seed and batches, the two paths' losses
   over 50 steps agree to float tolerance (state the tolerance and why). Adopt it if it is faster by more than 5%;
   report both step times either way. In the same PR.
3. Smokes on Modal (human, 2026-12-09, replaces O2): as soon as the PR's code and suites are green, run them from
   the PR's head commit, without waiting for the merge. A 1,000-step smoke of each of the four runs, in parallel,
   1 x H100 each, about $6-7 total; run 4's smoke may use a briefly trained sigma predictor. Plus a kill-and-resume
   test: kill at step 500, resume, and match a straight run's state at step 1,000.
   Runs 2 and 3 then launch from main only if the merged tree is identical to the tested commit (`git diff` empty);
   otherwise rerun the smokes on main first.
Steps 1-3 now (human: "launch all the checks and data loading fix runs first").
Runs 2 and 3 are pre-approved to launch on Modal as soon as every check passes (human, 2026-12-09: "queue run 2
and 3 right behind"), from main after the human merges the PR. All must hold, else report and launch nothing:
CPU and GPU suites pass on the merged commit; the compile equivalence check passes (or compile is not adopted);
all four 1,000-step smokes finish with finite loss and gradients, a falling loss, the expected tile counts
and the same 8 clean fields;
the kill-and-resume test continues from the saved step with the same state. Message the lead with the check
results and the two app IDs at launch.
Sigma predictor cancelled (human, 2026-12-09): the fit timed out at 60 min (about $4.6, no labels); do not
rerun it. Final evaluations of runs 2 and 3 run without sigma_predictor (no residual sigma_hat).
Checkpoint archive (human, 2026-12-10): after the final evaluation, upload every 10k checkpoint of runs 2 and 3
(ckpt-step*.pt, about 500 MB each, 20 files), with each run's scores.jsonl, train.log and sample grids, to the private
Hugging Face model repo eddykang06/noise-robust-flowmaps under ambient-flowmap/hagen-sweep/run{2,3}/ (create it
private if missing). Verify each upload by size and sha256 against the Modal volume before reporting; keep the
volume copies until then. Report the repo paths in your note.
4. Runs 1 and 4 on O2 still wait for the human's go-ahead. Runs 2 and 3: Modal, 1 x H100 each; runs 1 and 4 on O2 (gpu_requeue A100 80 GB or gpu_quad L40S,
   --time 4-00:00:00, resuming from checkpoints). If an O2 run has not started within 12 h, report it before
   moving it.
Compute: Modal cap $275 total for this sweep, including the GPU suite, scoring and final evaluation (human-approved
split). Budget from the real container's rate, check billing at each 10k snapshot, stop at the cap.

## Cancelled: native 512 x 512 learnability check (human, 2026-12-09)

Redirection (human): do not run the 512 check, and drop the mf_unet_hagen512 code. Hagen stays as it is: 2 x 2-averaged
256 tiles, configs/hagen.yaml unchanged (noise sigma about 0.12).

## Next: energy distance in the final evaluation (human, 2026-12-08)

Add energy distance as a generic final_eval metric (src/nrfm/metrics.py FINAL), on pixels and on Inception
features: E = 2 E|X - Y| - E|X - X'| - E|Y - Y'| between the generated samples and the reference set (unbiased
U-statistic form; chunked so 2,000+ samples fit in memory). No dataset names in metric code. Turn on
precision_recall (already implemented) and energy distance in configs/hagen.yaml's final_eval. Tests: a closed form
or known case (identical sets give ~0; two Gaussians with a known shift), and end to end on a small synthetic Hagen.
One PR to main; the human merges. Do not launch any run (the human decides after the U-Net check).

## Now: MeanFlow U-Net on Hagen, learnability check (human, 2026-12-08)

Decisions (human):
- Remove x-prediction everywhere: the XPrediction wrapper, the model.prediction option, its tests. MeanFlow
  predicts u directly. configs/hagen.yaml switches to MeanFlow (its run id changes by design; re-pin).
- Noise transform: keep the current GAT with its clip at 0, unchanged. Justification (lead): Hagen's raw noise is
  Poisson-Gaussian, so a variance-stabilising transform is required for a known sigma per image, and the GAT is the
  standard one (Makitalo & Foi 2013), already implemented and tested; the clip touches ~2.7% of pixels in kept noisy
  tiles, all dim background below the camera offset; it cannot affect a clean-only learnability check; refinements
  (linear continuation, exact inverse) add complexity without changing whether the model learns. Revisit only if
  the four-arm results show a problem in dim regions.
Model (human): one architecture per dataset, each a named model the config selects, each sized for its data; no
generic size options on one class. `mf_unet` stays py-meanflow's CIFAR-10 U-Net exactly (bitwise, same run id;
test that). Add a Hagen architecture as its own named entry (e.g. `mf_unet_hagen256`): the same SongUNet family,
1 in/out channel, img_resolution 256, six levels (256 -> 8, e.g. channel_mult [1, 1, 2, 2, 4, 4]), attention at 16,
EDM's sizing for larger images; its whole configuration in one place next to the CIFAR one. Hagen's config selects
it; augment: null (EDM's pipe interpolates, which would change the noise) with train.dihedral on. Everything else MeanFlow's: noise_robust_mf, v0 (t, r) sampler, ratio
0.75, norm_p 0.75, norm_eps 1e-3, lr 6e-4, Adam (0.9, 0.999), dropout as MF.
Learnability check (human-approved, Modal 1 x H100, cap $25): all 80 train fields clean (data.keep_noisy=false
with clean_frac 1, or the all-clean setting), 2x2-averaged 256, about 30k steps at batch 64 (~1.9M images, ~60 epochs);
EMA 0.999 (0.9999 lags in short runs; MF's value is kept for long runs) and the online weights both sampled; samples
under test tiles, FID vs test tiles and attn-free diagnostics every 5k. Pass: visible cell/actin structure and FID
falling steadily below the iMF pilot's best (459). Measure the step time first; if 30k steps exceeds the cap, report
before launching. One PR to main for the code (x-prediction removal, U-Net options, Hagen config); the check runs
from that branch.
4-step evaluation (human-approved 2026-12-08, after the check overran its cap at about $26.80): one Modal L4, about
$0.3, on the 20k EMA checkpoint. Sample 1, 2 and 4 steps from the same noise; report FID, precision and recall @4 in
scores.jsonl. Push a grid with a 4-step row and full-resolution 256x256 tiles under figures/hagen-unet/tiles-20000/
({real,s1,s2,s4}-NN.png).
Before the full Hagen run (human, 2026-12-08): (1) the GPU test suite on main at fab3050 (#26 merged without it), on Modal
(human, 2026-12-08: O2's queue put it at 12-12), one GPU, about $0.7, cancelling O2 job 62304150; (2) the memorization check (memorization.py) on the 20k EMA checkpoint, one
Modal L4, about $0.3 (approved). Report both: suite pass/fail with any failures; nearest-neighbour similarity of samples
against the training tiles (all 8 symmetries) next to the test-tile baseline, and the closest pairs.

## Now: nearest-neighbour similarity supports Hagen (human, 2026-12-08)

MeanFlow (`noise_robust_mf`, `mf_unet`) is the project's default flow map since PR #24 (merged; kondylisjg's exact
setup, verified bitwise against py-meanflow); iMF stays swappable by config. Microscopy proceeds with MeanFlow and
adaptive weighting, u-prediction as MeanFlow (no x-prediction).
Task now: make scripts/eval/final_eval.py's nn_references (and nn_similarity) work on Hagen. They read
observed.x, which the lazy Tiles dataset does not have: read the reference tiles through Tiles crops (chunked over
the kept positions, as the pilot's memorization eval does), for train and test, with the same 8 symmetries option.
Generic: no dataset names in eval code; any dataset whose build returns Tiles works. Test it against explicit
slicing on a few fields and end to end on a small synthetic Hagen. One PR to main off current main; the human merges.

## Now: MeanFlow vs iMF, both with adaptive weighting, pilot on Hagen (human, 2026-12-08)

Question: does MeanFlow with adaptive loss weighting produce anything coherent on the microscopy data?
A learnability pilot only, no claim. MeanFlow was removed from main on 2026-12-06: restore its objective from
git history (or the teammate's branch) on a separate branch, never on main.
- Data: Hagen 512 crops 2x2-averaged to 256, clean tiles of all 80 train fields (as arm B), f = 25%.
- Objective: MeanFlow (official form), adaptive weighting norm_p 1 (human-approved exception to norm_p 0).
- Model: imfDiT-B, patch 16, u-prediction as in MeanFlow; everything else official (gates at 0).
- Budget: 20k steps, batch 32; sample both the online weights and an EMA with decay 0.999 (0.9999 lags in
  short runs); FID vs test tiles and sample grids at 5k/10k/20k, plus attn_scale.
- Second arm (human): iMF with adaptive weighting (norm_p 1) in exactly the same setting (data, model, patch,
  u-prediction, gates, steps, batch, seed, EMA, evaluation); only the objective differs. Run both in parallel.
- Compute: Modal 1 x H100 per arm, cap $10 per arm, $20 total (human-approved). Report both arms' samples
  side by side next to the training tiles.

## Priority (human, 2026-12-07 ~13:20): Hagen first. GMM queue paused (stop ap-iQnog2G3OVMrzPwMoiDlmp) so the
LayerScale check and T2 get the GPUs; relaunch the remaining GMM runs within the $35 cap after them.

## Now: exact inverse-variance weighting, as a PR to main (human, 2026-12-07)

Derivation (lead): given x_0 and tilde x_t, y is Gaussian, so E[hat v | x_0, tilde x_t] = (tilde x_t - x_0)/t
(the clean conditional velocity) and Var(hat v | x_0, tilde x_t) = c_t/((1-t)^2 (1 - c_t)) = sigma^2/(t^2 (1 - c_t))
per dimension, with c_t = sigma^2 (1-t)^2 / t^2. [Corrected 2026-12-07: the lead's first version had c_t/(1 - c_t),
missing the 1/(1-t)^2; the agent's derivation is right.] Hence
Var(hat v | tilde x_t) = Var(eps - x_0 | x_t = tilde x_t) + d sigma^2/(t^2 (1 - c_t)):
a clean part that does not depend on sigma, plus an exact noise excess. Check this numerically (Monte Carlo on a self-contained 1-D Gaussian x_0, where v is closed-form) and in a
unit test.
Implement a weighting option, off by default (run ids unchanged): w(t, sigma) = 1/(V_clean(t) + d sigma^2/(t^2 (1 - c_t))),
V_clean(t) a running mean of the clean samples' (sigma = 0) per-sample loss in t bins, from past batches only
(never the current example), normalised to mean 1 over the batch, stop-gradient. Generic: no dataset names.
One PR to main, branched fresh from main, containing only objective.weighting: inverse_variance and its tests
(no GMM dataset; the GMM stays on claude/loss-weighting) (human). Run its CPU and GPU suites on Modal, about
$1-2 (human-approved, 2026-12-07); the human merges. Do not change the GMM runs in flight; propose the exact variant as a
fourth GMM arm (cost estimate) once they finish.

## Now: nonzero LayerScale init, then one overfit check (human, 2026-12-07)

T1 found the cause: the zero-initialised attention gates (attn_scale) stay near 0 in our short runs (about 0.01
vs 0.12 in the official model), so tokens neither mix nor see t. Fix (human-approved): a model option that
initialises the LayerScale gates to a nonzero value (0.1, as in CaiT), default 0 so every existing config and
run id stays bitwise identical; test that. Then one check: the T2 overfit setup at patch 16 (2x2-averaged 256,
8 tiles, 3k steps, batch 8, x-pred) with init 0.1, next to the zero-init T2 run; report samples next to the
tiles and the learned attn_scale. Compute: Modal, inside the $10 test cap (about $2). Do not launch the
four-arm run; report the setting and its cost and stop.

## Now, top priority: find why pixel samples are patch grids; full Hagen run done before Dec 11 (human, 2026-12-07)

The presentation is Dec 11, so a full Hagen run must finish by Dec 10. Clue (human): MNIST samples look fine
with the same imfDiT-B at patch 4 (16 values per token); W2S (768 values per token) and Hagen 512
(1,024 per token) fail with independent token blocks. Leading hypothesis: patch dimension at or above the
hidden width (768), not training length. Tests, in order, reporting after each:
T1 (CPU, minutes): token-mixing sensitivity (perturb one input patch, measure every output token) for the
   hagen and mnist configs, at init and on the pilot checkpoint; check the positional embedding's grid
   matches the token grid.
T2 (GPU, short): the patch-size ladder on 2x2-averaged 256 Hagen tiles, x-prediction, only the patch size
   varying: patch 4 (16 values), 8 (64), 16 (256). Overfit 8 fixed tiles for 3k steps each; show the 1-step
   samples next to the tiles. The smallest-cost patch that reproduces whole, coherent tiles wins.
T3 (only if all fail): the same ladder on MNIST-size crops, to separate the model from the data path.
Compute for T2/T3 (human, "do some tests"): O2 if a GPU starts within 1 h, else Modal 1 x H100, cap $10 total.
Then: report the winning patch size with step time, steps and cost for the four-arm run, and stop. Do not
queue or launch the full run: the human schedules it (human, 2026-12-07).

## Now: Hagen pilot failed (patch-grid samples); diagnose, then averaged 256 (human, 2026-12-07)

1. Diagnose first, on O2, no cost: the CPU token-mixing test (perturb one input patch, measure every output
   token; zero or permute the positional embedding; compare with the ImageNet-latent config), then the
   overfit test (1 tile and 8 tiles, 2-5k steps). Report both.
2. Data (human): Hagen tiles become 512 crops 2 x 2-averaged to 256 x 256 (650 nm/pixel, whole cells).
   Average after the GAT and the global affine map, so the noise stays Gaussian with sigma halved exactly;
   same fields, split, filter (decided on the 512 crop) and stride. A data option, off by default.
3. Model at 256: patch 16 if (1) finds and fixes a bug; otherwise patch 8. Then a short learnability check
   (arm B only) before any four-arm run. Any new Modal spend needs the human's approval.

## Now: loss weighting on a toy with an exact flow map (human, 2026-12-07)

Runs alongside the Hagen work. Compute (human): Modal, one L4 per run, 15 runs (3 arms + 2 clean controls,
seeds 42, 43, 44), about $25, cap $35 (human-approved).
**Mechanism.** The per-sample adaptive weight 1/(‖Δ‖² + c)^p depends on the target, so the minimizer is
no longer E[v̂ | x̃_t]: a σ-dependent bias, since noisy targets have larger residuals. A weight that
depends only on (t, r, σ) keeps the minimizer at v, because E[v̂ | x̃_t, σ] = v for every σ; the
efficient one is inverse variance, w(t, r, σ) = 1/Var(v̂ | t, r, σ).
**Exception (human):** this experiment may run the per-sample adaptive weight (norm_p 1) as a diagnostic
arm; everywhere else norm_p stays 0.
**Setup.**
- Data: a 2D two-mode GMM dataset module whose velocity is closed-form; the exact flow map is that
  ODE integrated with RK4 (a reference, not training). Corruption as in the toy convention: 33% clean,
  the rest Gaussian with σ² ~ U[0, 1].
- Arms (noise-robust iMF, MLP, everything else equal): (1) norm_p 0; (2) per-sample adaptive, norm_p 1,
  iMF's c; (3) inverse-variance: w(t, r, σ) = 1/(running mean of ‖Δ‖² in that (t, σ) bin), normalised
  to mean 1 over a batch, stop-gradient; a new objective option, off by default (run ids unchanged).
  Plus controls on all-clean data for arms 1 and 2 (separates the target's own bias from the noise).
- Metric: error against the exact flow map: MSE of the 1- and 2-step samples' maps Φ_{1→0}(ε) on a fixed
  ε set, and MSE of u_θ(x, r, t) against the exact u on fixed (x, r, t) draws, reported by σ bin of the
  training data where relevant; at 5 evaluation points through training. Seeds 42, 43, 44; mean ± SE.
**Prediction, fixed now:** (a) arm 2's final error exceeds arm 1's by more than seed SE on noisy data,
and by less (or not at all) on clean data; (b) arm 3's final error is within seed SE of arm 1's or below,
and it reaches arm 1's final error in fewer steps. If (a) fails, the bias is not measurable at this
scale: say so. If (b) fails, inverse-variance weighting is not worth carrying: say so.
Budget: same steps as the existing spiral toy runs; set steps, batch and evaluation points explicitly.
One PR off main for the GMM dataset and the weight option; the human merges. Results in your note.

## Now: Hagen 20x actin at 512 x 512, viability pilot (human, 2026-12-07)

Hagen 20x actin at 512 x 512 replaces W2S as the real dataset from now on (human). If this pilot looks
reasonable, Hagen is the dataset; W2S is dropped (its pipeline work stays on the branch, unreported).
1. Data (one dataset module, through `DATASETS`/`Batch` only): actin channel, 1 channel. Clean = high-SNR
   page, noisy = low-SNR page of the same field, GAT, one σ per image, no gain correction beyond what the
   diagnostics already fit. De-duplicate overlapping fields first (the 42 pairs with phase-correlation
   peak > 0.1: overlapping fields go to the same split); then 80 train / 20 test fields. 512² tiles,
   stride 64, 8 dihedral symmetries; test tiles at stride 64. Report the tile counts.
   Background filter (human): drop tiles that are mostly black or mostly background, not only dim ones.
   A pixel is foreground if it is above m0 + 3s (m0 = background mode, s = robust background spread, as
   for W2S); keep a tile only if its foreground fraction is at least f. Decide from the tile's own
   observed image (noisy tiles from the noisy image after a small smoothing, never from its clean pair).
   Before the pilot, show the human kept and dropped examples near the cut for f = 10%, 25% and 50%, with
   tile counts; the human picks f (25% if no answer). Apply the same rule to train and test tiles.
2. Model: x-prediction as a model option (as in pixel MeanFlow / JiT): the network outputs x̂ and
   u = (z − x̂)/t; objectives, noise-robust target and loss unchanged. Off by default: every existing
   config and run id stays bitwise identical; test that, and that x-prediction is an exact
   reparameterization. iMF-B at input 512, patch 32 (256 tokens). One PR off main for model and data;
   the human merges. The pilot runs from that branch.
3. First, a CPU check of the input scaling (per-tile range used, fraction of pixels near the bottom).
4. Pilot on Modal, 1 × H100 (human-approved), both arms in parallel, 20k steps each, snapshots at
   5k/10k/20k, sampled at 1 and 8 steps, cap $20 total:
   A. clean only, 10% of train fields (8 fields): tests memorization.
   B. clean only, all 80 train fields: tests whether the model learns this data at all.
   Pass criterion, fixed now: (i) B's samples look like actin cells to the human, and B's FID against
   the test tiles falls from 5k to 20k; (ii) for A, median DINOv2 nearest-neighbour similarity to the
   training tiles lies within the test baseline's IQR (test tiles vs training tiles), and the share
   above 0.95 is at most 2x the baseline's. If B fails, report it; it is a model problem, not a
   dataset one. Figures as for W2S (training tiles, generated next to nearest training tile,
   histograms).
Also: cancel the O2 CIFAR smoke 62030696 (human); .wt/cifar-cleanup is then free.

## Now: package layout refactor, behaviour-preserving (human, 2026-12-07)

Minimal, low-friction cleanup. One PR off main; the human merges. Start now on its own branch (the
W2S pilot runs from a frozen snapshot on Modal); the pilot keeps priority.

- **Package:** `git mv src/* src/nrfm/` so the code is `import nrfm` (src layout). Add a minimal
  `pyproject.toml` (setuptools, package-dir `src`, package `nrfm`) so `pip install -e .` installs it;
  `requirements.txt` unchanged. Rewrite every `src.` / `from src` import in src, scripts, tests and
  configs comments to `nrfm`.
- **Path anchors that move with the files (must be rerouted exactly):** `src/config.py`
  `REPO = Path(__file__).resolve().parents[1]` (becomes `parents[2]`); `src/datasets/__init__.py`
  default data root `parents[2]` (becomes `parents[3]`); `tests/test_models.py` `VENDORED` path
  (`src`/`models` → `src`/`nrfm`/`models`). Grep for any other `__file__`-relative path.
- **Scripts:** keep entry points at `scripts/` (train, sample, prepare_data, estimate_sigma,
  build_dataset, train.sbatch); move evaluation to `scripts/eval/` (eval, final_eval, nn_similarity,
  nn_plot, plot) and one-off utilities to `scripts/tools/` (import_imf, omni_classifier), with
  `__init__.py` so `python -m scripts.eval.final_eval` works. Update every reference (README,
  train.sbatch, docstrings' usage lines).
- **Remove `configs/cifar10/`** (a results index, human): move its settings table into the comment
  header of `configs/cifar10.yaml` and point `tests/test_cifar10.py` there. No config's content changes.
- **Proof that nothing changes, as tests:** full suite on CPU and on a GPU node (report pass/skip
  counts); every pinned run id unchanged; bitwise single-GPU training parity (imf and
  noise_robust_imf, 300 steps: losses, net, ema, opt, sched, rng) against main before the PR;
  `python -m <module> --help` succeeds for every script; an existing run directory and a labels file
  from before the PR load through `load_run` / `build_dataset` (nothing pickled refers to `src.`);
  `git grep -n "src\." -- src scripts tests` finds no stale imports; runs/ and data/ resolve to the
  same absolute paths as before.


## Now: W2S data pipeline (human, 2026-12-06)

Build the W2S pipeline now, in parallel with the memorization pilot. One PR off main; the human
merges. It must slot into the existing data-agnostic pipeline (`DATASETS` + `Batch` only; no
dataset-specific code in training, objectives, sampling or evaluation), be clean and readable,
and every decision below must be enforced by a test. No training runs; a smoke after the PR.

**Data** (IVRL W2S raw, `raw/readme.txt`): FOVs 001–080 train, 081–120 test; each FOV has
`wf_channel{0,1,2}.npy`, 400 × 512 × 512 uint16. One sample = one FOV as a **3-channel image**
(the channels stacked; they image the same cells).
- **Splits (seeded):** 4 validation FOVs from 1–80; 8 clean FOVs (10% of 80) from the rest; the
  other 68 noisy. Test FOVs 81–120 are never read when building training data and never used for
  model selection.
- **Clean sample:** the 400-frame average, `sigma = 0`.
- **Noisy samples:** per noisy FOV and k in {1, 2, 4, 8}, one block of k **consecutive** frames at a
  seeded start, blocks non-overlapping within the FOV, averaged. So 4 noisy images per noisy FOV.
- **No per-frame gain correction** (measured ~1% of the noise variance, note 5a65942).
- **Noise transform:** per channel, Poisson-Gaussian (a, b) fit on training FOVs only, with the dark
  offset as in micro_diag; generalized Anscombe; then **one shared affine rescale across channels**, so
  a single frame's noise std is the same in every channel and each sample has one scalar sigma.
  A k-frame average has sigma_1 / sqrt(k). Estimated sigma goes through the existing `data.sigma_hat`.
- **Tiles 256×256 (human, 2026-12-06: generations must be coherent cell images; 64 and 128 show
  fragments):** training at stride 32 (9 × 9 per image) × the 8 dihedral symmetries, precomputed and
  cached (off-device, like FMD); validation and test at stride 32 too (test: 40 × 81 = 3,240 tiles, so
  FID and energy distance are stable), no symmetries; test tiles come only from test FOVs.
- **Background filter (goal: drop pure-black background only; c = 3 checked visually, dropped tiles
  are black on a fixed scale):** per channel, from the tile means of
  the clean training tiles (the 76 training FOVs' 400-frame averages): m0 = histogram mode, s = 1.4826 ×
  MAD of the tile means below m0 (mirrored: the empirical background spread), threshold = m0 + 3s; drop
  a tile only if its mean is below the threshold in **every** channel; the same rule, on each tile's own
  mean, for clean, noisy, validation and test. (Otsu was tried and cut real dim structure: 54–69%.)
- `prepare_data w2s` does the one-time work (it reads the archive; no network download needed if the
  zip is present).

**Config `configs/w2s.yaml`:** `imfDiT_B_2` with `input_size: 256`, `patch_size: 16` (256 tokens),
`in_channels: 3`, `num_classes: 0`; `noise_robust_imf`, unconditional, `norm_p: 0`; `precision: tf32`;
sampler and final_eval steps [1, 2, 4, 8]; train budget left as clearly marked placeholders (the
human sets it after the pilot). The 5 arms as overrides listed in a short `configs/w2s/README.md`
(not run): all-clean (76 FOVs' averages), clean-only (8), naive (noisy samples treated as clean),
noise-robust with known sigma, noise-robust with estimated sigma.

**Evaluation:** FID, precision/recall, nearest-neighbour similarity to training tiles, and a new
general **energy distance** metric in pixel space and in Inception-feature space, against test tiles.
Energy distance goes in `src/metrics.py` / `final_eval` as a general option any dataset can use;
existing metrics' outputs must not change.

**Tests (each decision enforced):** no FOV in two splits and test FOVs never read by the training
build; tile counts equal the formula per split; noisy blocks consecutive and non-overlapping; sigma
labels exactly sigma_1 / sqrt(k), clean exactly 0; shared scale gives equal single-frame noise std
across channels (and the transformed noise is close to N(0, sigma^2) on bright pixels, within a stated
tolerance, on a small real subset or a simulated Poisson-Gaussian stack); the 8 symmetries are
distinct and applied to clean and noisy; the filter matches the rule and is identical across splits;
data O(1); `w2s` exposes the same interface as the other datasets; `configs/w2s.yaml` builds and its
run id is pinned; a CPU training step with a tiny DiT; energy distance is zero for identical sets,
symmetric, and matches a closed form on Gaussians; every other config's run id and the core files
(objectives, sampling, data, config, corrupt, models) byte-identical to main.


## Now: CIFAR-10 on iMF only; remove MeanFlow (human, 2026-12-06)

The flow-map instantiation is **iMF only**. Supersedes the earlier CIFAR cleanup spec. One PR off
main; the human merges. Build on your local branch (43b4563) where useful.

- **Remove MeanFlow entirely:** `src/objectives/noise_robust_mf.py` (and the `ambient_mf` /
  `noise_robust_mf` entries in `OBJECTIVES`), its augmentation, `mf_unet` and `src/models/meanflow/`
  (vendored, CC BY-NC-SA), the 11 MeanFlow configs in `configs/cifar10/`, `configs/cifar10/run_all.sh`,
  MeanFlow tests and `tests/reference/ambient_mf_e104e4e.py`, the MeanFlow branch of
  `omni_classifier.draw_t`, and README/docstring mentions. The `train.deterministic` and
  `train.compile` switches existed only for MeanFlow: remove them (training is deterministic, as
  before PR #17). Keep `precision: tf32` (allowed globally).
- **Keep (general):** corruption ops (Laplace, `levels`, per-sample `seed`, `split`; documented as
  repo-wide), `save_split`/`prepare_data cifar10`, `src/datasets/cifar10.py`, the multi-GPU path,
  `write_manifest` (atomic write). The Omni classifier tool stays only if it works with the iMF
  objective unchanged; otherwise remove it too and say so.
- **`configs/cifar10.yaml`** (as on your branch): iMF-B/2, 3 channels, unconditional;
  `noise_robust_imf`, `norm_p: 0`; tf32; no augmentation; 10% clean split; batch 256, 100k steps,
  iMF optimizer defaults, `eval_every: 20000`. **Sampling steps 1, 2, 4, 8** in `sampler.steps` and
  `final_eval.steps`. Corruption settings as `corruption=` overrides listed in
  `configs/cifar10/README.md` (Gaussian σ 0.25/0.5/0.75, Laplace and uniform σ 0.5, blur 0.8).
- **Unchanged, byte for byte:** `src/objectives/imf.py`, `src/objectives/noise_robust_imf.py`,
  `src/sampling.py`, `src/metrics.py`, `src/data.py`, `src/config.py`, the iMF models; every
  non-CIFAR config and its run id (pinned in tests). After removing the switches, `train` must behave
  exactly as at main 5c634b0 on one GPU (same seed, determinism, checkpoint keys).
- **Tests:** full suite green; the CIFAR config builds, its run id is pinned, every listed override
  builds, a CPU step with a tiny DiT runs; the 2-GPU smoke (step time, peak memory per GPU, GPU type)
  with steps [1, 2, 4, 8]. **No run beyond the smoke** until the lead relays the cost and the human
  approves.


## Now: FMD vs W2S data diagnostics (human, 2026-12-06)

Decide which microscopy dataset is the main real-noise application. Candidates: FMD (already
downloaded; pipeline on main) and W2S (Zhou et al., ECCVW 2020, arXiv 2003.05961;
github.com/IVRL/w2s, raw data datasets.epfl.ch/w2s/W2S_raw.zip; 120 fields × 3 wavelengths × 400
raw frames, 512 × 512; split 240 train / 120 test; license not stated). The method needs: a clean
subset (high-SNR averages) of the same distribution; real noisy captures (no added noise); noise
additive and about Gaussian with known σ after a fixed transform. Diagnostics only: no training,
no change to main. One small script on your branch, CPU jobs via `interns/bin/submit`, data under
`$RI_SCRATCH`. Check W2S's download size first and stay within quotas (a subset of fields is
fine for noise statistics; say which).

Same protocol for both, per setup (FMD: the 9 non-wide-field setups) or wavelength (W2S),
training fields only (never FMD field 19 or the W2S test split):
1. **Noise model.** Per-pixel temporal mean vs variance over the raw repeats; fit Poisson-Gaussian
   (a, b); R², share of unclipped pixels, (a, b) spread across fields. FMD wide-field failed this
   (a, b 10–20× Table 1, 45–82% unclipped), and W2S is wide-field: the key question.
2. **Saturation and clipping** fraction of raw pixels.
3. **Gaussianity after the generalized Anscombe transform.** Residuals (frame − mean of the other
   frames, scaled for the mean's own noise): std, skew, excess kurtosis, a normality test and QQ
   plot, per intensity bin (photon-starved bins separately). Photons per pixel (from a).
4. **Spatial correlation** of residuals at lags 1–2, horizontal and vertical.
5. **Temporal effects.** Mean intensity vs frame index (photobleaching), frame-to-frame global
   intensity fluctuation beyond the noise model (illumination), residual correlation between
   consecutive frames, sub-pixel drift between frames.
6. **Clean reference quality.** Noise left in the average (σ/√N) relative to signal; single-frame
   vs average SNR; how far the average is from any single frame's signal (bleaching bias).
7. **Real noise levels available** without adding noise: which averaging levels exist (FMD
   avg2–16 overlap; W2S avg levels?) and whether they use disjoint frames.
8. **Scale:** distinct fields, train/test sizes, number of 128 × 128 crops.

**Update (human, 2026-12-06): σ will come from our σ estimator, not from calibration.** Known
per-sample σ is not required, only a clean (or roughly clean) subset; the repeats' measured σ
is ground truth to score the estimator. So weigh most: the clean subset's quality (6) and the
noise shape after the transform (3): close to Gaussian and about one σ per image, since the
estimator predicts a single σ per sample. Add:
9. **Homogeneity within an image:** after the transform, residual std across intensity bins and
   image regions; how well one σ per image describes the noise.
10. **Calibration dependence:** the transform needs per-setup (a, b). Say whether (a, b) from a
   few clean or repeated fields transfer to the rest, and how sensitive the transformed σ
   (and Gaussianity) is to a 10–20% error in (a, b).

Report in your note and to the lead: one comparison table over 1–10, matplotlib figures
(mean–variance fits, QQ plots, bleaching curves) under your experiment folder, the job IDs, and a
recommendation against the criteria above. Never fabricate a number; mark anything unmeasured.


## Done: rename ambient iMF to noise-robust iMF (human, 2026-12-06; main ac8f956, suite job 61990900 green)

The method is **noise-robust iMF** everywhere from now on: code, configs, tests, docs, new
run ids, your note and the runs file. Nothing else changes. **No PR (human, 2026-12-06):**
branch off main, and once every test below passes push it to main directly as a
fast-forward (never force), then report the commit to the lead, who reviews it on main.

- Objective `noise_robust_imf` (`src/objectives/noise_robust_imf.py`, via `git mv`), config
  `configs/noise_robust_imf.yaml`; `configs/fmd.yaml`, `scripts/estimate_sigma.py`, tests,
  comments and README use the new name ("noise-robust iMF" in prose; README already does,
  so only its config paths change).
- **Back-compatibility.** Keep `ambient_imf` in `OBJECTIVES` as an alias of the same function,
  so existing run directories (stored `config.yaml`), checkpoints and `runs/*.jsonl` still
  load, evaluate, sample, final-eval and resume. Old configs keep their old run ids
  (the run id hashes the config, name included); new runs get `noise_robust_imf-s…` ids.
- **Proof that nothing breaks, as tests:** (1) the full suite passes; (2) for the same seed
  and batch, `noise_robust_imf` and `ambient_imf` give bitwise-identical losses and
  gradients; (3) the run id of an `ambient_imf` config is unchanged (pin
  `ambient_imf-s42-ed9ba52b` for `configs/ambient_imf.yaml` at main with `slug=demo seed=42`
  and corruption `{clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 1.0}]}`);
  (4) the new config equals the old one except the objective name; (5) an existing
  `ambient_imf` run directory loads through eval and sample. CPU tests first; a ~15 min GPU
  smoke through `interns/bin/submit` only if a GPU path changed.
- The direction slug (`ambient-flowmap`), its branch and existing run directories keep
  their names.


## Next experiment: unknown σ, separate estimator (2026-12-01)

**Question.** If each noisy sample's σ is unknown, does ambient iMF trained on σ
estimated by a separate network come close to ambient iMF with the true σ?

**Setup.** The current spiral toy unchanged (D = 64, n = 100k, 25% clean (human, 2026-12-01), Gaussian
noise, iMF settings as in the note), except each noisy point draws its own σ with
σ² ~ U[0, 1] (`uniform_var`, `src/corrupt.py`). The true σ of noisy points is used
only by the oracle arm and to score σ̂.

**Estimator.** A small MLP g(y) → (μ, log s), μ = predicted log σ, trained on the
clean training points only (hold out 10% for checks), fresh noise every step:
σ ~ log-uniform[0.01, 2], y = x + σ·η, loss (log σ − μ)²/(2s²) + log s. Adam
1e-3, 20k steps, batch 1024. Then label each noisy sample once with σ̂ = e^μ (keep s
for later). Before any generator run, report on held-out clean points with fresh
noise: RMS error of log σ̂ against σ, and the fraction with σ < σ̂·e^{2s}.

**Quick pass first (human, 2026-12-01: results as soon as possible).** 50k updates
(human), evaluated every 10k: at n = 100k, W2 at 1 and 2 steps was no worse at 40k
than at 100k (60274565, 60291354). Run the estimator and all three arms in one job on one
GPU, as `sweep.sbatch` runs arms in parallel, with `--partition=gpu_requeue,gpu_quad,gpu`
and a `--time` sized from the earlier runs. Submit it this turn, before other work.

**Arms** (seed 42 only (human, 2026-12-01), W2 in 64-D at 1, 2, 4 and 8 steps):
1. ambient iMF, true σ (oracle)
2. ambient iMF, σ̂ (plug-in; the current loss with σ := σ̂)
3. iMF treating noisy points as clean (naive)

**Evidence.** One seed gives a signal, not a result: report arm 2's gap to arm 1
(and to arm 3) beside the sampling-seed spread (five sampling seeds, as in 60226916). The
kill criterion (arm 2 not within 2 SE of arm 1 in W2 at 2 steps) applies once seeds 43–44 are run.

**Figure (human, 2026-12-01).** When the job ends, one matplotlib PNG (`figures.py`):
a grid, rows = clean reference, oracle, plug-in, naive; columns = 1, 2, 4, 8 steps;
each panel 4096 samples projected onto the spiral's plane, same axes everywhere.
Save it under `research/experiments/ambient-flowmap/figures/` and name it in your note.

**Out of scope for now.** An upper-bound arm (human, 2026-12-01), EM refinement, the confidence window, a time head on the
generator, other D, uniform noise.

## Next: σ-estimator robustness, then 50% clean (human, 2026-12-02)

The quick pass (25% clean, 50k) is done: plug-in ≈ oracle, but no arm learned the
spiral. Seed 42 only for everything below. Estimator, arms, sampling and figure as in
the quick pass unless stated. Add to every generator evaluation, in the spiral's plane:
**precision** (fraction of samples within r = 0.05 of the nearest clean reference
point) and **recall** (fraction of reference points with a sample within r), beside W2.

**1. Estimator robustness (first; minutes per fit, one job).** Train and score the σ
estimator, on σ² ~ U[0, 1] corruption, for: D ∈ {2, 8, 64} (50k clean points);
clean points ∈ {1k, 5k, 25k, 50k} (D = 64); and uniform instead of Gaussian noise
(D = 64, 50k clean). For each: RMS error of log σ̂ on the noisy points against their
true σ, overall and in σ bins, and coverage of σ < σ̂·e^{2s}. Prediction: RMS error
≈ 1/√(2(D − 2)), so ≈ 0.09 / 0.29 / large at D = 64 / 8 / 2.

**2. 50% clean, 100k updates** (D = 64, n = 100k, evaluated every 10k). Arms: oracle,
plug-in, naive (human, 2026-12-02: no clean-only arm for now). Same W2 table (5 sampling seeds) and sample grid, plus precision/recall.

**3. Clean-count sweep (only if the oracle in 2 recovers the spiral).** 50k noisy
points fixed, clean points ∈ {1k, 5k, 25k}, 100k updates; arms oracle, plug-in, naive.

## Now: one general corruption pipeline (human, 2026-12-03)

One PR off main; concise; lead reviews before merge.
1. **One entry point:** each dataset's `build` returns clean data; `build_dataset`
   applies the corruption for every dataset. ImageNet's corrupted-latent cache moves into
   that shared step (same key), out of `imagenet.py`.
2. **Corruption = `clean_frac` + a list of ops applied in order to the noisy subset**,
   from a small op registry:
   - `additive`: `noise: gaussian | uniform`, and either `sigma` (fixed) or `var_max`
     (σ² ~ U[0, var_max] per sample). Replaces the four wrapper functions. Sets `sigma`.
   - `blur`: Gaussian blur on images, width `sigma_px` (fixed or a [lo, hi] range per
     sample); raises a clear error on non-image data. Not used in experiments yet.
3. **`Batch`:** `sigma` = the additive Gaussian part; a per-sample flag records that a
   non-Gaussian op (blur) was applied. Ambient objectives raise a clear error if a
   training batch contains flagged samples, until the human chooses a method for them.
4. **Checks:** additive Gaussian matches the forward process exactly; blur matches
   torchvision's `gaussian_blur` on fixed inputs; per-sample levels reproducible from the
   seed; the noisy samples' noise statistics per dataset (spiral, MNIST, ImageNet);
   run-id pins updated deliberately (the renamed fields change ids) and listed in the
   PR; the spiral's noise values change (rotated draws, same distribution): say so.

## Now: nearest-neighbour similarity, model-agnostic (human, 2026-12-03)

**Supersedes the details below where they differ.** Start now, as its own PR off main,
independent of PR A. The metric must work on samples from **any** model, regardless of
its training data:
- **Core:** `nn_similarity(samples, reference, features) -> per-sample max cosine
  similarity` (+ index of the nearest neighbour), on plain tensors. No dependency on our
  checkpoints, configs, objectives or training data.
- **Script:** `scripts/nn_similarity.py --samples <file> --reference <file or dataset
  split> --features <name>`: samples from any model as an image or array file (npz/pt;
  uint8 images or float vectors); reference as a file or one of our dataset splits
  through the dataset registry. Writes the per-sample similarities, quantiles,
  fraction above the threshold, and a histogram.
- `final_eval` calls the same core function for our own checkpoints; that wiring can
  land with or after PR A.
- Exact search, concise code, tests pinning exact values (as below).

## Next PR after final eval A: nearest-neighbour similarity (human, 2026-12-03)

A diversity / memorization metric for trained checkpoints, as the ambient papers use:
for each generated sample, the similarity to its nearest neighbour in the training data.
- **General:** one metric `nn_similarity` in the metrics registry, selectable in any
  config's `final_eval.metrics`; features from a small feature registry chosen per
  dataset (`final_eval.nn_features`): raw coordinates for flat data (the spiral), DINOv2
  embeddings for images. Cosine similarity; nearest neighbour by exact search in
  batches (GPU).
- **Reference sets:** the clean training subset; for synthetic data, also the clean
  signals x of the noisy training points (known there).
- **Outputs:** per sample, the max similarity; recorded quantiles (median, 90th, 99th)
  and the fraction above `nn_threshold` (default 0.95) in the runs file; the full
  distribution saved as an array; one matplotlib histogram overlaying the arms.
- **Checks:** a training sample scores similarity 1 against itself; a fixed test set
  of known duplicates and non-duplicates scores as expected; deterministic; no
  dataset-specific code in the eval script. Separate PR, after PR A merges; lead
  reviews before merge.

## Now: FMD fluorescence-microscopy data pipeline (human, 2026-12-03)

**Update (human): push the infrastructure now; the exact mapping is decided later.**
Implement your proposed mapping as config options with placeholder defaults, not fixed
choices: `data.setups` (list; default the three Confocal_MICE, Confocal_FISH,
TwoPhoton_MICE, pooled, with the setup as the class label), `data.clean_fields`
(default 3), `data.clean_sigma` (0 or calibrated), `data.crop` (128), wide-field
excluded. Field 19 = test (never used in training or selection), field 20 = validation.
Open the PR once tests and the GPU smoke run pass; the lead reviews; the human merges.

First real-noise application: FMD (Zhang et al., CVPR 2019, arXiv 1812.10366). Runs in
parallel with the final-eval PRs. One PR off main; lead reviews before merge.

1. **Dataset analysis first** (a short section in your note, before code): the exact
   layout (setups, fields of view, frames per field, averaging levels, bit depth, size),
   the standard test split and which subsets the literature reports on (e.g. confocal
   fish/mice, two-photon mice), the released noise calibration (Poisson a, Gaussian b per
   image), intensity ranges, and license. Then how we map it onto our setting: which
   images count as clean (50-frame averages) vs noisy (raw frames or 2–16 averages), the
   clean/noisy split by field of view (no field in both), per-sample σ after the
   variance-stabilizing transform, and how the test split stays untouched by training
   and model selection.
2. **`src/datasets/fmd.py`** in the `DATASETS` registry, same interface as mnist/
   imagenet: `build(cfg, corrupt, gen)` returns a `Batch` with **real** noisy images and
   per-sample `sigma` (0 for clean; calibrated σ after the transform), `reference`,
   `figure`, `to_images`, `ON_DEVICE`. Here the noise is in the data: `corruption.name:
   none`, and the clean fraction is a data option (`data.clean_fields` or a fraction).
   The transform and its inverse live in this module only.
3. **`scripts/prepare_data.py`** entry (download, unpack, a cached tensor layout under
   `$NRFM_DATA`); **`configs/fmd.yaml`** (model, budget, `sigma_estimator: cnn`,
   `final_eval` once that PR lands); run-id pin test extended to it.
4. **Checks**: CPU unit tests (shapes, split disjointness, test split excluded, sigma
   only on noisy samples, transform round-trip); after the transform, residuals of
   noisy images against their 50-frame average have variance ≈ 1 and little spatial
   correlation (report, don't gate); a short GPU training smoke run with
   `ambient_imf`. Send me the analysis as soon as it is written.

**ON HOLD (human, 2026-12-03): M4Raw / MRI. Keep the analysis in the note; no further
code, jobs or PR until the human decides. Open questions: per-row noise normalization;
repetitions differ in signal (averages are not clean); fastMRI + k-space noise as the
alternative.**

**M4Raw low-field MRI (human, 2026-12-03), same PR as FMD ("data pipelines").**
Data pipeline only; the human will specify the evaluation later.
1. **Analysis first** (in your note, sent to the lead): layout (0.3 T, subjects,
   coils, slices, contrasts T1w/T2w/FLAIR, repetitions per protocol), file format
   (fastMRI-style HDF5 k-space), any noise prescan or background region, official
   splits, license.
2. **Mapping:** work in complex, coil-whitened, coil-combined image space, where the
   noise is additive Gaussian (magnitude images are not; use them only for figures).
   Single repetitions are noisy; the repetition average is the cleaner reference.
   Per-scan σ from the coil noise covariance. Split by subject (no subject in both).
3. **`src/datasets/m4raw.py`** in `DATASETS`, same interface as fmd/mnist: `Batch` with
   2 channels (real, imaginary), per-sample `sigma`; `to_images` gives magnitude for
   figures and metrics. `prepare_data.py` entry, `configs/m4raw.yaml`, run-id pin.
4. **Checks:** CPU unit tests (subject-disjoint splits, σ only on noisy samples,
   whitening makes the noise covariance ≈ identity on a noise region); report the
   noise statistics; short GPU smoke run with `ambient_imf`.

FMD clean subset (human, 2026-12-03): the 50-frame averages are clean, σ = 0 by
default; a data option gives them the calibrated σ_raw/√50 for an ablation. M4Raw:
keep only acquired phase-encode lines, then crop (not pad) to the model size.

PRs for the data pipelines (one per dataset is fine); lead reviews before merge. Pipelines
only for now; evaluation and experiments come later from the human.

## Done: general final evaluation, standard for ImageNet: in progress (see below)

## Now: general final evaluation, standard for ImageNet (human, 2026-12-03)

One PR off main. Training-time monitoring stays as is; add a separate final evaluation
that any dataset plugs into through its config, so training and eval code stay general.
- **`final_eval:` config section** (per dataset): `n_samples`, `class_balanced`,
  `steps` (sampler step counts), `omega` (list of guidance scales), `reference`
  (where the real statistics come from), `metrics`. Defaults per config; nothing
  dataset-specific in the eval code itself.
- **Reference statistics** through the dataset module (`final_reference(cfg)`), not
  the eval script: the dataset returns real features or precomputed statistics.
- **`scripts/final_eval.py <run_dir>`**: loads the checkpoint (EMA), samples
  `n_samples` (class-balanced if set) for every `steps` × `omega`, scores with the
  config's metrics, appends one runs-file record per setting (kind: final_eval).
- **ImageNet 256 = iMF's protocol**: FID-50K (50 per class) against **iMF's own
  ImageNet-train statistics** (`imagenet_256_fid_stats.npz`, Lyy0725/iMF), with iMF's
  uint8 conversion; report FID against ADM's `VIRTUAL_imagenet256_labeled.npz` beside
  it. Plus Inception score and precision/recall; 1 and 2 steps; ω sweep, including
  iMF's published setting (ω = 8.0, guidance interval [0.4, 0.65]).
- **Checks**: (1) our Inception features reproduce ADM's reference statistics, e.g.
  FID ≈ 0 between our statistics of the reference batch's own images and its stored
  statistics; (2) FID of real ImageNet images against the reference is small (report
  it); (3) spiral and MNIST run `final_eval.py` end to end; CPU unit tests; run-id pins
  unchanged. Lead reviews; merge only after the review.
- **Rigorous parity with iMF (human): bars fixed in advance.**
  1. *Evaluator parity:* on the same 50k sample batch, ADM's official evaluator
     (TensorFlow, `evaluator.py` from openai/guided-diffusion) and ours agree: FID within
     0.1 absolute, IS within 1%, precision/recall within 0.01.
  2. *Decoding parity:* our latent → image path (SD-VAE ft-MSE, iMF's normalization
     undone, uint8, size) matches iMF's on a fixed latent batch, pixel-exact or report
     the max difference and why.
  3. *End-to-end parity, if iMF released checkpoints:* load an official iMF-B/2
     checkpoint (`iMF-B-2.pth`) into our model and reproduce its published 1-step
     FID-50K (3.39 paper / 3.37 repo, ω = 8.0, interval [0.4, 0.65]) within 2% relative,
     against iMF's statistics. If no checkpoint exists, say so and
     skip.
  4. *Robustness:* same seed → identical samples and scores; sampling batch size does
     not change results (beyond floating point); class balance exact (50 per class);
     a resumed or rerun final_eval appends nothing twice; each record names the
     checkpoint step, reference file hash and evaluator settings.
  Report every number with its job ID in the PR; a failed bar blocks the merge.
  **Two PRs (human):** first the code with checks 1, 2 and 4; then check 3 (official iMF
  checkpoint parity) in a follow-up PR.

## Done: end-to-end check of the σ pipeline on main (human, 2026-12-03)

On main (b87adfe or later), no code changes unless a bug turns up. One short GPU job:
spiral D = 64, n = 100k, 50% clean, σ² ~ U[0, 1], seed 42.
1. `scripts/estimate_sigma.py` with the config defaults; report stop step and
   noisy-point RMS.
2. Train oracle (true σ) and plug-in (`data.sigma_hat=<labels>`) for 5k updates each,
   eval at 5k (W2 at 1, 2, 4, 8 steps).
Pass if: no errors; the labels file is accepted (fingerprint); the two runs have
different run ids; plug-in's W2 is within 10% of oracle's at 2 and 8 steps. Report job
IDs and numbers; a bug found here goes in a PR, reviewed by the lead.

## Done: σ estimator trains to convergence (human, 2026-12-03)

One PR off main, replacing the fixed step count. The estimator must be trained
sufficiently on any data, so stop on a held-out plateau:
- **Validation set**: the 10% held-out clean points, corrupted once with a fixed seed
  and the training prior; deterministic RMS log-σ error.
- **Every `eval_every` (1k) steps** score the EMA weights; stop when the best error
  has not improved by more than `min_delta` (1%, relative) over `patience` (5)
  evaluations; `min_steps` 5k, `max_steps` 200k; keep the best EMA weights.
- **Record** the final validation error, the step it stopped at, and whether it hit
  `max_steps`, in the runs-file record. Config keys in `sigma_estimator:` for all
  configs; remove the fixed `steps`.
- **Checks**: CPU unit tests (stops on a plateau; hits max_steps when forced; best
  weights kept; deterministic validation set); run ids of all configs unchanged; one
  GPU run of D = 64 and D = 8 reporting stop step and validation error. Lead reviews;
  merge only after the review.

## Done: verify and harden the σ estimator on main (human, 2026-12-02)

PR #4 is merged (main 0c90585) on a smoke check only. Make it rigorous, in a new PR
off main. Bars are fixed in advance; report each with its job ID.

1. **Training unchanged.** For `configs/imf.yaml` and `configs/ambient_imf.yaml`
   (clean, gaussian and uniform corruption, as in the earlier consolidation checks),
   train 2k steps on main 1fdefbe and on main 0c90585, same GPU type, deterministic:
   checkpoints and runs-file metrics must be **bitwise identical**.
2. **Same labels as the branch.** For the 50%-clean, D = 64 config with
   `uncertainty: true`, main's `scripts/estimate_sigma.py` and the branch's
   `sigma_est.py` must give **bitwise identical** σ̂ and s. If not, find why.
3. **Full-length accuracy** (human, 2026-12-02: superseded; estimator uses EMA weights,
   decay 0.999, and 50k steps by default; no strict bar for now; report RMS against
   theory and coverage).
   Original: 20k steps, 50% clean, both modes, D = 64 and D = 8:
   RMS log-σ error on the noisy points ≤ 1.1 × 1/√(2(D − 2)) (0.10 at D = 64, 0.32 at
   D = 8); with uncertainty, coverage of σ < σ̂·e^{2s} in [96%, 99%].
4. **Label fingerprint.** Save a hash of (data, corruption, seed) in the labels file;
   `build_dataset` raises if it does not match the config. Unit test: a labels file
   from another `var_max` with the same seed must be rejected.
5. **Configs and docs.** `scripts/estimate_sigma.py` raises a clear error when the
   config has no `sigma_estimator` section; README section on the two-step workflow
   (estimate, then train with `data.sigma_hat`).

6. **Estimator registry** (same PR): `ESTIMATORS = {"mlp": ..., "cnn": ...}` selected
   by `sigma_estimator.name`, as `MODELS` is. Both map y to log σ (and s with
   `uncertainty`), so `fit`/`label`/`checks` are shared. `cnn`: a few 3×3 conv layers,
   global average pooling, linear head, for [B, C, H, W] data (MNIST, ImageNet
   latents). Each dataset's config sets its default. ImageNet latents: train the
   estimator on exactly what the generator sees (x + x_std·ε resampled, corruption on
   the normalized mean), or it will read posterior noise as σ. Tests: both networks
   satisfy the interface; a short `cnn` fit on MNIST runs without error.

7. **Estimator training prior = the flow map's time sampler** (human, 2026-12-02; same
   PR). Default: draw t exactly as the objective does (iMF: logit-normal with the
   objective's `P_mean`, `P_std`), set σ = β_t/α_t (our linear path: t/(1−t), as one
   function in `src/path.py`), y = x + σ·η. Make the prior swappable for an ablation,
   like the networks: `sigma_estimator.prior` selects from a small registry,
   `flow_schedule` (default), `log_uniform` (keeps `sigma_min`, `sigma_max`),
   `uniform_t`. Nothing else in the pipeline depends on which prior is used. Tests: the
   default prior reproduces the objective's t distribution (same seed, same draws);
   each prior runs a short fit. Item 3's bars apply to the default prior.

**One PR for all of 1–7** (human). CPU tests first, then GPU jobs. Open the PR with all results; the lead reviews it;
merge only after every bar passes and the lead has reviewed (human-authorized).

## Done: σ estimator to main, as a PR (human, 2026-12-02)

**Update (human): speed first.** Replace the checks below with one bare-bones CPU smoke
job: import everything, fit the estimator for a few hundred steps on a small spiral,
label, and train ~50 steps with `data.sigma_hat` set and with it unset; no errors is
the bar. Then open the PR and merge it into main yourself (human-authorized). Note in
the PR that only the smoke check ran.

Port the σ estimator onto **main** (not this branch's older `src/`) in a PR from a
new branch off main. The human reviews and merges; do not merge it yourself. No
Claude attribution in commits or the PR.

- **`src/sigma_estimator.py`**: the network, `fit(clean, cfg)` and `label(...)`.
  Two modes behind one config flag `uncertainty`: off = regress log σ with plain
  squared error; on = also predict s, Gaussian likelihood in log σ. Default off.
- **Config block `sigma_estimator:`** with explicit steps (20k), batch (1024), lr
  (1e-3), σ range [0.01, 2], `uncertainty`.
- **`data.sigma_hat`** (labels file) read by `build_dataset`: noisy points take σ̂,
  clean points keep 0, assert the clean/noisy split matches. This replaces the
  runtime swap in `train_arm.py`.
- **`scripts/estimate_sigma.py`**: fit on the clean points, label the noisy ones,
  save the labels, append one runs-file record (unique run id).
- **Scope**: flat data (MLP) only; image estimators later. Precision/recall and the
  confidence window are not in this PR.
- **Checks** (CPU first, then one short GPU job): configs without `sigma_hat`
  train bitwise as on main (spiral cases, as in earlier consolidations); main's
  estimator gives the same labels as this branch's for the same seed and config;
  a short fit at D = 64 reaches RMS log-σ error < 0.15. Put job IDs in the PR.
- **Pitfalls you flagged**: keep `sigma_estimator` out of the run-id hash (like the
  path fields), so existing run ids do not change; apply `data.sigma_hat` before the
  `keep_noisy` filter. The agent opens the PR (human, 2026-12-02).

## Paths

This direction predates `interns/`. Its note stays at
`research/experiments/ambient-flowmap/README.md`, its runs file at
`research/runs/ambient-flowmap.jsonl`, and its scripts under
`research/experiments/ambient-flowmap/`; keep using them, since queued jobs and
scripts depend on these paths. Keep the note's existing sections and content;
do not condense it to `interns/templates/experiment.md` (its `## Blocked on`
is the **Needs you** section). `research/bin/` is gone: submit with
`interns/bin/submit` (no direction argument) and run `interns/bin/news`.

## Decisions

- 2026-12-07: real dataset is Hagen 20x actin at 512 x 512 (human), replacing W2S; pixel space with
  x-prediction, patch 32. SD-VAE latents are ruled out: pixel Gaussian noise is not Gaussian of known σ in latent space.
- 2026-12-01: no robotics in this direction. The Push-T proposal is not approved
  and the 2026-11-27 robotics redirect is withdrawn; drop both from the note.
- 2026-12-02: framing (human): the method is a general plug-in for any teacher-free
  flow map (ambient target on the velocity/diagonal term; self-consistency terms
  unchanged); MeanFlow/iMF is the instance we run.
- 2026-12-02: the σ-estimation pipeline stays general (human): any network mapping y to
  log σ (and s) plugs in through the estimator registry; nothing outside the network
  depends on which one is used.
- 2026-12-02: adaptive weighting off project-wide (human; interns/README.md): plain
  squared error, `norm_p: 0`, in every arm.
- 2026-12-03: the σ estimator is infrastructure (human): defaults (plateau stop, patience
  20, EMA 0.999) and no further tuning unless a dataset's reported error is poor. Focus
  returns to the theory and flow-map training.
- 2026-12-03: reporting scope (human): the toy (synthetic tasks, with the theory),
  ImageNet, and the scientific datasets (FMD, M4Raw). MNIST stays in the code but is not
  reported.
- 2026-12-03: every data pipeline interfaces only through the `DATASETS` module
  interface and `Batch` (per-sample `sigma`); no dataset-specific code in training,
  objectives, sampling or evaluation (human).
- 2026-12-03: the human merges every PR (human). Open PRs and report them to the lead;
  never merge, even where an older section of this brief authorizes it. The lead reviews
  and tells the human when a PR is ready.
- 2026-12-01: baselines are optional (`interns/README.md`); compare against the
  arms this brief names.
- 2026-12-06: the method is named noise-robust iMF (`noise_robust_imf`) in code,
  configs, run ids and writing (human); `ambient_imf` remains only as a load alias. The
  rename goes to main directly as a fast-forward, without a PR (human); other work still
  goes through PRs the human merges.
- 2026-12-06: microscopy dataset is **W2S only** (human), from the FMD vs W2S diagnostics (note
  b5d8a17): W2S's 400-frame clean reference has ~10× less residual noise than FMD's avg50, negligible
  bleach bias and drift, white noise and lighter tails. FMD's pipeline stays in the code but is not
  reported (as MNIST). W2S: FOVs 1–80 train, 81–120 test (archive readme).
- 2026-12-06: Modal approved for the CIFAR smoke only (human): 2× H100, cap $10, one Modal script on
  the direction branch (an exception to the no-launch-wrapper rule). Full runs on Modal need a
  separate go-ahead with a cost estimate.
- 2026-12-06: W2S memorization pilot on Modal approved (human): arms A (8 clean FOVs) vs B (76),
  clean data only, iMF-B/2 at 256×256×3 with patch 16 (256 tokens), 4×H100, batch 128, 20k steps; cap $60.
  **Pass criterion, fixed before the run (human):** arm A is reasonable only if (1) its generated tiles are
  no closer to the training tiles than held-out test tiles are (median DINOv2 nn similarity within the
  test baseline's IQR, and the share above 0.95 at most 2× the baseline's), and (2) the human judges the
  samples visually coherent cells, not blur. If either fails, the W2S direction switches to a dataset
  with many more clean fields.
- 2026-12-06: scope of the real-data experiment (human): the goal is a reasonable result on one
  real dataset, to show the method is not limited to toys, not an elaborate benchmark. Keep it
  minimal: one dataset (W2S if the pilot passes, else Hagen 20x), one clean fraction, the arms
  clean-only / naive / noise-robust / all-clean, one run each; no sweeps or extra machinery. Pilot-only loader in a
  branch script; the W2S pipeline itself is not built until the human finalizes the spec.
