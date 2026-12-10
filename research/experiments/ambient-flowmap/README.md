---
status: running
result: "Hagen sweep, final eval at 100k (1,024 samples, seeds 42-44): noise-robust run 3 beats clean-only run 2 at 1 step (FID 55.9 vs 79.3, 22x seed SD; energy distance 14x Inception, 9x pixels); at 2 steps FID 37.2 vs 39.4 (2.5x SD, under the 3x bar), pixel energy 9.7x for run 3, Inception energy favours run 2. Kill criterion undecided: run 1 (naive) not run."
---

# ambient-flowmap

**Claim.** On the two-armed spiral with 25% of training points corrupted by noise of known level σ, noise-robust iMF (noisy points supervise the velocity only above their noise level, through an unbiased target) gives 1-step samples with lower W2 to the clean distribution than iMF that treats the noisy points as clean.

**Kill criterion.** Fixed before the first run (checkerboard, MeanFlow, energy distance): dead if, in at least 2 of 3 noise levels σ ∈ {0.1, 0.3, 1.0}, ambient MeanFlow's mean 1-step energy distance is not lower than the better of naive and clean-only MeanFlow by more than 2 SE over seeds 42–44, at matched forward passes. The human ruled (2026-11-10) that the spiral/iMF/W2 experiment runs without a kill criterion.

**Results.** GMM loss weighting (brief 2026-12-07), final: 100k steps, 06188ba, mean ± SE over seeds 42–44 (job 62148329; `figures/gmm/gmm-{summary.json,curves.png}`):

| arm | map_mse@1 | map_mse@2 | u_mse |
|---|---|---|---|
| plain (norm_p 0) | 0.268 ± 0.002 | 0.068 ± 0.0002 | 0.385 ± 0.002 |
| adaptive (norm_p 1) | 0.022 ± 0.0001 | 0.031 ± 0.003 | 0.400 ± 0.004 |
| inverse variance | 0.265 ± 0.003 | 0.063 ± 0.0003 | 0.352 ± 0.0008 |
| plain, clean data | 0.265 ± 0.003 | 0.045 ± 0.0005 | 0.313 ± 0.0007 |
| adaptive, clean data | 0.029 ± 0.011 | 0.036 ± 0.009 | 0.416 ± 0.008 |

Verdict against the fixed prediction:
- **(a) fails.** On the map metrics the adaptive arm is far lower, not higher. On u_mse it is higher on noisy data (+0.015 ± 0.004) and even more so on clean data (+0.103 ± 0.008), not less. The adaptive weight's u cost is not noise-driven, and its 1-step map gain holds without noise.
- **(b) holds on u_mse and map_mse@2.** Inverse variance is within SE or below on all three metrics, and reaches plain's final u_mse by 60k and map_mse@2 by 80k. On map_mse@1 it is within SE but matches plain's final value only at 100k, so not faster there.
- Plain's large 1-step map error (≈ 0.27) is the same with and without noise.
- u_mse by t (62163408), t < 0.2 / 0.2–0.33 / 0.33–0.43 / 0.43–0.5 / ≥ 0.5:
  - plain 0.83 / 0.50 / 0.40 / 0.31 / 0.20;
  - adaptive 0.70 / 0.24 / 0.15 / 0.14 / 0.42;
  - inverse variance 0.74 / 0.41 / 0.33 / 0.27 / 0.21.

  The adaptive weight moves accuracy from t ≥ 0.5 to t < 0.5, below even plain on clean data, and it does the same on clean data, so it reweights rather than corrects noise. Inverse variance improves every bin below t = 0.5, where noisy samples train, at a small cost above it.

Caveat: arm 3 at 06188ba lets an example's own residual enter its weight (coefficient 0.01 / bin count). The exact, past-batch form is on claude/inverse-variance (PR #22, closed unmerged).

Hagen (Modal, all with figures in `figures/{hagen-pilot,patch-ladder,mnist-timescale}`):
- **Pilot** (ap-JO4e0uzmQ4ELXcJyModEiA): both arms give independent 32×32 patch blocks and fail the fixed criterion. Arm B at 20k, evaluated on O2 (62098852): FID 416 (1 step) / 518 (8 steps), DINOv2 nearest-neighbour median 0.21.
- **T1:** trained attn_scale is about 0.01, against 0.12 in the official ImageNet iMF.
- **T2, LayerScale 0.1, T3:** nothing overfits 8 tiles in 3k steps, MNIST included, on EMA (0.9999 keeps 74% of the init) or online weights.
- **MNIST** as on main is still patch noise at 5k steps (online FID 824).
- Spend: pilot $19.58 of $20; diagnostics about $9.4 of $10.

**Hagen MeanFlow vs iMF pilot (brief 2026-12-08), done.**
- Launched 00:51 in Modal app ap-AGqVCohzO16ExhFkM3EzuP (modal_hagen_mf.py, 5259a4a), 1 × H100 per arm, cap $10 each.
- Setting for both: averaged 256, 80 clean fields, imfDiT-B/16, u-pred, gates 0, 20k × 32, EMA 0.999; EMA and online scored every 5k.
- Objectives:
  - MeanFlow on branch claude/hagen-meanflow 66c628d (#20's objective restored), at ImageNet settings: logit-normal(−0.4, 1), 25% r ≠ t, norm_p 1;
  - iMF with norm_p 1.
- **Result at 20k: neither arm is coherent.** Samples are still independent 16 × 16 patch blocks, some with actin-like texture inside a block, against cell-filled training tiles (`figures/hagen-mf/{meanflow,imf}/`).
  - EMA FID at 1 step for 5k / 10k / 15k / 20k: MeanFlow 617 / 622 / 633 / 519, iMF 587 / 500 / 479 / 459.
  - attn_scale reaches 0.017 in both.
  - Spend is about $12 of $20 (estimated from step time; billing not yet posted).

**MeanFlow U-Net Hagen check (brief 2026-12-08), done at 20k.**
- Setup: `mf_unet_hagen256` with 64 channels, 2 blocks per level, six levels and attention at 16; MF's objective and recipe; all 80 fields clean; batch 64; EMA 0.999 plus online weights; 20k steps (the $25 cap).
- Runs: ap-ao8eowES7xNsDnRc5SHR4R stopped at 5k (my in-process scorer OOM'd); ap-ja0YkIqjpD5yWyNyXlODaw resumed it, scoring each snapshot on an L4.
- **At 5k: coherent cells with actin fibres** (`figures/hagen-unet/samples-ema-5000.png`).
  - EMA FID: 147 at 1 step, 76 at 2 steps.
  - Online FID: 196 at 1 step, 108 at 2 steps.
  - Against the best DiT pilot (459).
- At 10k (`samples-ema-10000.png`): sharper cells. EMA FID 99 at 1 step and 57 at 2 steps, still falling; online FID 208 and 104, flat.
- At 15k: EMA FID 104 at 1 step (flat since 10k) and 44 at 2 steps (still falling); online FID 146 and 81.
- **At 20k: passes the learnability criterion** (cells with actin structure; FID falling, far below 459).
  - EMA FID at 1 step for 5k / 10k / 15k / 20k: 147 / 99 / 104 / 93.
  - EMA FID at 2 steps: 76 / 57 / 44 / 35.
  - Precision / recall at 2 steps: 0.08 / 0.07 → 0.21 / 0.31.
  - Online FID at 20k: 157 at 1 step, 59 at 2 steps.
  - **4 steps at 20k** (EMA, same noise; human-approved): FID 30.3, precision 0.22, recall 0.44, against 35.4 / 0.21 / 0.31 at 2 steps and 93.4 / 0.02 / 0.08 at 1 step. The 1- and 2-step values reproduce the earlier scores exactly.
    - Grid: `samples-ema-20000.png`, with a 4-step row.
    - Full-resolution tiles: `tiles-20000/{real,s1,s2,s4}-NN.png`.
- **Spend over the $25 cap: $27.03** (billing $23.94 + $3.09, including the 4-step evaluation, about $0.2, and the stopped memorization run). Cause: I bounded it with $4.6/h per H100, a rate measured on the earlier 4-CPU, 32 GB containers, but this launcher requested 8 CPUs and 64 GB (about $5.2/h), and I didn't check billing during the run.
  - The memorization run was stopped unfinished.
  - The memorization check (approved 2026-12-08, one L4, about $0.3) timed out at 45 min with no result, about $0.8.
    - Cause: about 250k DINOv2 ViT-L encodings (31k training tiles × 8 symmetries) are too slow for an L4.
    - Skipped (human): no rerun.
    - For sweep budgets: the final evaluation's nearest-neighbour step (8 symmetries of about 31k training tiles) costs about $1.5 per run on an H100.
- PR #25 (code) merged (CPU suite 211 passed at 68ab9f5). PR #26 (energy distance in final_eval; Hagen turns on precision/recall and energy) merged. Main at fab3050 tested on Modal (human-approved): CPU 214 passed, 14 skipped; GPU (L4) 228 passed, 39.5 min, about $0.7.
- After 20k: the memorization check on the final snapshot (memorization.py, `--mode memo`), then stop (human: no new runs until they decide).

**Final-evaluation metric set (brief 2026-12-10): PR #30 open** (claude/final-metric-set 8d4e8cd, for the human to merge). Suites: CPU 278 passed, GPU 301 passed. Spectral on the 24 saved sets reproduces spec2.json (max |diff| 1.1e-16). Contents:
1. hagen.yaml metrics: fid, fd_openphenom, spectral, pixel energy, nn_similarity; precision_recall dropped.
2. Energy distance on pixels only.
3. nn_references keeps the clean training tiles before encoding.
4. A `spectral` FINAL metric matching the lead's spec2.py, copied to $RI_SCRATCH/spectral/:
   - clip to [-1, 1], subtract each image's mean, 2D Hann window, power radially averaged per integer radius and over the set;
   - 21 log-spaced edges over 1–128 cycles per tile, rounded to integers with duplicates dropped, giving **17 bands** (the brief's "20 bands" was imprecise; lead, 2026-12-10);
   - the mean over bands of |Δ log10 P| against all clean test tiles.
   - Computed on the samples' model-scale tensor: FINAL metrics get it as one extra argument; the reference keeps model-scale tiles (lead's choice (b)).
   - A test reproduces spec2.json on the saved sets.

**Memorization baseline (brief 2026-12-10), done.**
- Setup: final_eval's nn_similarity exactly (main; DINOv2; 27,312 references = 3,414 clean training tiles × 8 symmetries) on 3 disjoint seeded sets of 1,024 real clean test tiles; nn_baseline.py on one H100.
- The first try, on an L4, timed out at 60 min (about $0.8): nn_references encodes all 29,609 × 8 rows.
- Similarity to the nearest training tile:

  | | median | p90 | p99 | max | share above 0.95 |
  |---|---|---|---|---|---|
  | set 0 | 0.885 | 0.917 | 0.932 | 0.939 | 0 |
  | set 1 | 0.886 | 0.918 | 0.935 | 0.963 | 0.1% |
  | set 2 | 0.883 | 0.917 | 0.934 | 0.956 | 0.1% |
  | pooled | 0.885 | 0.918 | 0.934 | 0.963 | 0.07% |

- Real held-out tiles are as close to the training tiles as the samples (median 0.88 for run 2, 0.86 for run 3), so there is no sign of memorization.
- Arrays (nn_clean_similarity, nn_clean_index, test_index): hf://eddykang06/noise-robust-flowmaps/ambient-flowmap/hagen-sweep/nn-baseline/ and /vol/out/sweep/nn-baseline/, verified by size and sha256.

**10k-sample final evaluation (brief 2026-12-10), done.** Runs 2 / 3, 100k EMA, seed 42, vs all 7,651 clean test tiles, main's code (e444afc = aae4124); samples kept in each run's final_eval/ on the volume; records in research/runs/ambient-flowmap.jsonl with weights "ema":

| steps | FID 2 / 3 | Inception energy 2 / 3 | pixel energy 2 / 3 | fd_openphenom 2 / 3 |
|---|---|---|---|---|
| 1 | 71.8 / 48.0 | 2.36 / 1.63 | 5.64 / 0.49 | 6.18 / 4.55 |
| 2 | 31.2 / 28.6 | 0.73 / 0.80 | 7.56 / 0.53 | 2.30 / 2.32 |
| 4 | 29.1 / 29.3 | 0.56 / 0.83 | 4.44 / 0.06 | 1.49 / 2.07 |
| 8 | 33.4 / 28.6 | 0.57 / 0.75 | 1.23 / 0.57 | 1.44 / 2.12 |

- Spend after it: $245.71 of $275.

**EMA weights only** (human, brief 2026-12-10): every evaluation uses the EMA weights (final_eval's load_run reads ckpt["ema"]); the online scores in the training snapshots were diagnostics.

**Hagen four-run sweep (brief 2026-12-09): steps 1–3, then stop for the human's go.**
- Step 1, data loading on an H100 (4 CPUs, 32 GB; data_timing.py, run 3's 30,981 tiles, batch 64): not a bottleneck.
  - Real 0.7616 s/step against compute-only 0.7599 (+0.2%, under the 5% threshold).
  - Host batch preparation 0.094 s/step, overlapped with GPU work; GPU utilisation 99.5% in both.
  - So the CPU crop path and the 4 CPU / 32 GB container stay. 100k steps take about 21 h, about $97 per run.
- Step 2b, compiling the whole step: 0.7633 against 0.7633 s/step (loss-only compile), so not adopted; reverted (fb24886).
- Step 2, the sweep PR's code (claude/hagen-sweep 274b7bc; calibration on the 8 clean fields only, naive switch, CPU RNG in checkpoints, sampling seeds and the σ predictor in final_eval), with tests:
  - Suites at 91772e7: CPU 219 passed; GPU 173 passed, 4 failed (all of test_similarity), wall clock 1,479 s.
  - Cause: train() turns on TF32 process-wide for Hagen and leaves it on, so after test_hagen's in-process training, test_similarity's GPU cosines were off by about 1e-4 (against a tolerance of 1e-6). Fixed in tests/conftest.py, which now restores the flags after every test.
  - Shards are now balanced by per-test seconds instead of per-file: test_training alone took 1,442 s of about 1,700, which capped the wall clock at 24 min.
  - Suites at 274b7bc (Modal): CPU 219 passed, 16 skipped; GPU 235 passed; wall clock 834 s. PR #27 open for the human's merge.
- Step 3, smokes from 274b7bc (four runs × 1,000 steps and kill-and-resume, 1 × H100 each):
  - Runs 1–3 pass: finite loss, weights and Adam moments; weights change from 500 to 1,000; same clean fields [7, 28, 29, 51, 60, 62, 74, 78].
    - Loss, mean of the first and last 5 logged points: run 1 (naive) 17.0 → 11.4, run 2 (clean-only) 17.0 → 9.9, run 3 (known σ) 12.0 → 7.6.
    - Tiles: 29,609 for runs 1 and 3 (26,195 noisy in run 3), 3,414 for run 2. That is 30,981 at main fab3050 before, since the thresholds are now fit on the clean fields only.
  - Kill at 500 and resume matches the straight run at 1,000 bitwise (net, EMA and optimizer).
  - Run 4 passes on a rerun; the first try failed in my harness, not the PR (estimate_sigma got no slug).
    - Loss 11.0 → 6.7.
    - The σ predictor was fit on 3,073 clean tiles (341 held out), 2,000 steps (the cap). It labelled the 26,195 noisy tiles with an RMS log error of 0.47.
  - **Step 3 passes.** Runs 2 and 3 launch on Modal after the human merges PR #27, if main equals 274b7bc; runs 1 and 4 wait for the human.
- Launcher for runs 2 and 3: `modal_sweep.py --mode launch`, run with `modal run --detach`.
  - Each run trains on its own H100 (4 CPUs, 32 GB, 24 h timeout) and keeps every 10k checkpoint as /vol/out/sweep/run<n>/ckpt-step<k>.pt.
  - Each snapshot is scored on its own L4 (EMA and online FID at 1 and 2 steps vs 2,000 clean test tiles).
  - Billing is checked every 10 min, and training is cancelled at $265 of the $275 cap. Spent before launch: $15.33.
  - The snapshot and scoring path is untested until the first 10k snapshot, about 2 h into the run; training itself is the smoke-tested path.
- Final evaluation of runs 2 and 3: `modal_sweep.py --mode final --run n`, one H100 each, without a σ predictor. Armed 07:05 ET on 12-10 to start automatically when the launcher logs each run as finished (run 2 about 09:00, run 3 about 09:45); logs final-run{2,3}.log in $RI_SCRATCH/modal.
- **OpenPhenom and DINOv2 Fréchet distances (brief 2026-12-10).**
  - PR branch claude/fd-features at 6a8aa04: `FEATURES` gains `dinov2` (the pinned ViT-L/14 class token, reused) and `openphenom`, and the final-eval metrics gain fd_dinov2 and fd_openphenom; timm==1.0.11 is pinned.
  - OpenPhenom: revision 0f92333685f6, weights sha256-checked. Its encoder is rebuilt from the repo's own modules without transformers, whose loading versions need huggingface_hub < 1. It equals the official MAEModel.predict bitwise at C = 1 and C = 3 (CPU check). Its instance norm removes per-tile brightness and contrast.
  - Validation thresholds, fixed before running (fd_validate.py), against all clean test tiles, per extractor:
    1. two disjoint halves: FD < real-noisy FD / 3;
    2. noise σ 0.05/0.1/0.2 and blur 0.5/1/2 px on 1,024 seeded tiles: FD rises strictly from the uncorrupted subset;
    3. the real noisy tiles: FD > 3× the subset's.
    - Scoring (modal_fd.py --mode score) refuses to run unless OpenPhenom passes all three.
  - Redirections (human, 2026-12-10): OpenPhenom only, so no fd_dinov2; then rigorous integration tests before the PR.
  - **Validation passes** (run at 6a8aa04; OpenPhenom's computation is unchanged since), fd_openphenom vs Inception FID:
    - halves: 0.020 vs 4.5;
    - clean 1,024 subset: 0.022 vs 8.4;
    - noise σ 0.05 / 0.1 / 0.2: 9.9 / 27.7 / 66.1 vs 36 / 91 / 182;
    - blur 0.5 / 1 / 2 px: 2.4 / 8.1 / 14.0 vs 11 / 37 / 93;
    - real noisy: 26.7 vs 86.4;
    - 8 clean training fields: 0.56 vs 33.7.
  - PR #29 merged (aae4124 = tested head e444afc). Suites: CPU 271 passed, GPU 294 passed.
  - **fd_openphenom for the 24 sweep sets** (from e444afc on the saved 1,024-sample sets; seeds 42-44, mean ± SD; records in research/runs/ambient-flowmap.jsonl), run 2 / run 3:
    - 1 step: 6.20 ± 0.08 / 4.53 ± 0.04 (run 3 better, 21.8× SD);
    - 2 steps: 2.34 ± 0.05 / 2.32 ± 0.02 (tie);
    - 4 steps: 1.53 ± 0.09 / 2.07 ± 0.03 (run 2 better, 5.9×);
    - 8 steps: 1.42 ± 0.10 / 2.13 ± 0.06 (run 2 better, 7.4×).
    - References: clean subset 0.022, 8 clean training fields 0.56, real noisy 26.7.
    - The same pattern as Inception energy: run 3 wins at 1 step, the runs tie at 2, run 2 wins at 4-8. Run 3 stays at about 2.1 from 4 steps on. The lead's radial power-spectrum check (seed 42; 1,024 samples per set against 2,048 clean test tiles) argues against residual noise:
      - run 3 has no high-frequency excess, only a small deficit at the finest scales: −0.02 relative log10 power at 4 and 8 steps, −0.07 at 1 step;
      - real noise at σ = 0.112 gives +0.30;
      - so the plateau looks like slight softness, plus lower contrast at 8 steps. For scale, 0.5 px blur alone scores 2.5 on OpenPhenom.
      - My noise-trace guess is withdrawn.
    - PR #29 merged as aae4124. `git diff origin/main e444afc` is empty, so these records stand as main's; no recompute.
- **Paired denoising (brief 2026-12-10), done, then dropped.** Redirection (human, brief 2026-12-10): not in the paper or the presentation, so no further work; this run, its records and its HF archive stay as the record. fd_validate.py reuses its tile pairing.
  - Setup: 1,024 seeded test-tile pairs; σ = 0.112 (t_σ = 0.101); 100k EMA weights; denoise_eval.py; figures/hagen-denoise/.
  - PSNR / SSIM (± SE) and FID:

    | estimator | run 2 | run 3 |
    |---|---|---|
    | noisy input | 25.06 / 0.408, FID 86.4 | same |
    | jump, 1 step | 30.69 / 0.881, FID 32.2 | 30.65 / 0.872, FID 26.1 |
    | jump, 2 steps | 30.69 / 0.881, FID 31.1 | 30.67 / 0.879, FID 29.3 |
    | jump, 4 steps | 30.67 / 0.880, FID 24.5 | 30.66 / 0.882, FID 33.8 |
    | posterior mean | 30.52 / 0.855, FID 45.6 | 30.37 / 0.836, FID 48.5 |

    - SE is about 0.08 dB PSNR and 0.002 SSIM.
    - FID of the 1,024 long exposures: 8.4.
  - Both runs denoise about equally well: +5.6 dB, SSIM 0.41 → 0.88.
  - Paired run 3 − run 2: PSNR −0.05 dB at 1 step, −0.15 dB for the posterior mean; SSIM −0.009 at 1 step and +0.002 at 4 steps. These are small but many paired SEs; the SEs cover tile variance only, from one training seed.
  - The flow-map jump beats the posterior mean on SSIM and FID; the posterior mean is blurrier.
  - Per-tile arrays: hf://eddykang06/noise-robust-flowmaps/ambient-flowmap/hagen-sweep/denoise/, verified by size and sha256.
- Checkpoint archive (human, brief 2026-12-10): done, 66 of 66 files verified by size and sha256 against the volume (download and Hub). Location: hf://eddykang06/noise-robust-flowmaps (private) at ambient-flowmap/hagen-sweep/run2/ and run3/. Each run has ckpt-step10000..100000.pt (10 files), scores.jsonl, train.log, samples-{ema,net}-*.png and training.png. Volume copies kept.
- **Launched (2026-12-09, 11:25 ET)**: PR #27 merged as a2b411e, and `git diff origin/main 274b7bc` is empty. Runs 2 and 3 are on Modal app ap-LLCP3Khanylu4dQ4VbqcU1 (detached, 11:36 ET), one H100 each, from main a2b411e, each logging to its own train.log. The first launch, ap-FhAKlr6hxW8CRvoTzOH8Bx, was stopped at minute 7 because the two runs' losses were mixed in one log; it cost about $1.
  - Run 2: noise_robust_mf-s42-c350d3f1, 3,414 tiles.
  - Run 3: noise_robust_mf-s42-df106348, 29,609 tiles, 26,195 of them noisy.
  - Spent at relaunch: $16.88 of $275.
  - 10k (EMA, at 1 / 2 steps): run 2 FID 474.8 / 458.2, run 3 FID 455.5 / 431.9, precision and recall 0.
    - EMA 0.9999 still carries about 37% of the initial weights at 10k.
    - Online weights at 1 / 2 steps: run 2 219 / 72.5, run 3 150 / 85.7.
    - Loss (mean of logged values over the last 5k steps): run 2 9.21, run 3 7.25.
    - Spend $45.23.
  - 20k (EMA, at 1 / 2 steps): run 2 FID 399.7 / 310.1, run 3 FID 314.1 / 227.2.
    - Online weights at 1 / 2 steps: run 2 153.7 / 77.5, run 3 141.1 / 132.1; run 3's 2-step online FID rose from 85.7.
    - Loss: run 2 9.86, run 3 8.09.
    - Spend $65.07.
  - 30k (EMA, at 1 / 2 steps): run 2 FID 177.0 / 116.4, run 3 FID 175.1 / 73.0.
    - Online weights at 1 / 2 steps: run 2 87.3 / 41.6, run 3 100.3 / 58.8; run 3's 20k dip reversed.
    - Loss: run 2 9.22, run 3 7.54.
    - Spend $85.53.
  - 40k (EMA, at 1 / 2 steps): run 2 FID 88.5 / 44.5, run 3 FID 94.3 / 44.7.
    - Online weights at 1 / 2 steps: run 2 104.3 / 41.4, run 3 83.4 / 66.3.
    - Loss: run 2 9.49, run 3 7.40.
    - Spend $106.09.
  - 50k (EMA, at 1 / 2 steps): run 2 FID 72.0 / 33.4, run 3 FID 67.0 / 42.4.
    - Online weights at 1 / 2 steps: run 2 87.7 / 42.4, run 3 89.1 / 54.9.
    - Loss: run 2 9.79, run 3 7.47.
    - Spend $135.49.
  - **Final evaluation (100k, EMA, 1,024 samples vs all 7,651 clean test tiles, seeds 42-44; mean ± SD over seeds; research/runs/ambient-flowmap.jsonl, git a2b411e):**

    | steps | FID run 2 | FID run 3 | Inception energy 2 / 3 | pixel energy 2 / 3 |
    |---|---|---|---|---|
    | 1 | 79.3 ± 1.1 | 55.9 ± 0.8 | 2.29 / 1.61 | 5.80 / 0.55 |
    | 2 | 39.4 ± 0.9 | 37.2 ± 0.6 | 0.72 / 0.80 | 7.75 / 0.60 |
    | 4 | 37.6 ± 1.4 | 37.8 ± 0.5 | 0.55 / 0.83 | 4.59 / 0.09 |
    | 8 | 41.0 ± 1.1 | 37.0 ± 0.2 | 0.53 / 0.75 | 1.30 / 0.54 |

    - Kill criterion, against run 2 only (run 1 not run), with spread = the larger seed SD:
      - At 1 step, run 3 beats run 2 by more than 3x the spread on FID (21.7x) and on both energies (14.1x, 9.0x).
      - At 2 steps, the FID gap is 2.5x (fails). Pixel energy passes (9.7x), but Inception energy favours run 2 (5.3x).
      - The criterion needs run 1, so it is undecided.
    - Pixel energy is large for run 2 at every step count. That fits a global intensity mismatch from training on 8 fields, not sharper cells; I have not checked this.
    - Recall at 2–8 steps is higher for run 2 (0.43–0.48 vs 0.35–0.37). Precision is about 0.01 for both.
    - No memorization: the median DINOv2 similarity to the run's own training tiles is 0.86–0.88, and at most 0.3% of samples exceed 0.95.
    - Spend: $236.84 at the end of training, plus 2 final evaluations of about 10 min each.
  - Run 3 was preempted by Modal (SIGTERM) at about step 43,500 (about 20:50 ET) and resumed from its 40k checkpoint: about 45 min and $3.5 lost. Deterministic algorithms are off, so the resumed trajectory is not bitwise; all run 3 scores from 50k on come from it.
  - 60k (EMA, at 1 / 2 steps): run 2 FID 69.8 / 36.5 (2-step up from 33.4), run 3 FID 61.3 / 38.0 (down from 42.4).
    - Online weights at 1 / 2 steps: run 2 108.4 / 45.7, run 3 102.8 / 44.4.
    - Loss: run 2 9.26, run 3 7.21.
    - Spend $156.76.
  - 70k (EMA, at 1 / 2 steps): run 2 FID 70.2 / 36.5 (flat since 60k), run 3 FID 57.2 / 36.3.
    - Online weights at 1 / 2 steps: run 2 107.4 / 49.9, run 3 110.4 / 51.7.
    - Loss: run 2 9.37, run 3 7.48.
    - Spend $178.46.
  - 80k (EMA, at 1 / 2 steps): run 2 FID 70.0 / 36.4 (flat since 60k), run 3 FID 52.1 / 35.0.
    - Online weights at 1 / 2 steps: run 2 127.2 / 71.4, run 3 88.3 / 46.3; run 3 leads on all four.
    - Loss: run 2 9.27, run 3 7.21.
    - Spend $199.99.
  - 90k (EMA, at 1 / 2 steps): run 2 FID 73.1 / 36.8, run 3 FID 52.2 / 34.8.
    - Online weights at 1 / 2 steps: run 2 103.2 / 43.4, run 3 87.2 / 47.4.
    - Loss: run 2 9.07, run 3 7.29.
    - Spend $224.17.
  - Redirection (human, typed 2026-12-09): after every 10k snapshot, email the human the sweep page (online and EMA samples, FID curves; artifact EP85pFv92p3BVJXQPD8Hkg, figures/hagen-sweep).
  - Redirection (lead, relaying the human): message loss and FID at every 10k snapshot. The loss is the mean of the 10 logged single-batch values over the last 5k steps.
- σ predictor (human "go", 2026-12-09): `--mode sigma`, ap-W9op5OLA0zEpn0hl7ElOMs, one H100. It hit the 60-min bound unconverged and saved nothing (about $4.6; estimate_sigma saves only at the end). In the smoke, the validation error was still falling fast at 2k steps. Redirection (human, brief 2026-12-09): predictor cancelled, not to be rerun or capped; runs 2 and 3's final evaluations run without residual σ̂.
  - Modal spend for the sweep app so far: $10.34 (timing, compile, smokes), plus $3.56 for suites.

**Hagen at native 512 (brief 2026-12-09): cancelled by the human; Hagen stays at 2 x 2-averaged 256.**
- Before the cancel, only the sizing run ran: Modal ap-r2Fnzw3Cv8qyqHUSFzHw1g, 00:49–00:57, $0.59.
  - `mf_unet_hagen512` (width 64, 2 blocks, seven levels, attention at 16), batch 16: 0.63 s/step over steps 100–300.
  - Peak GPU memory 76.9 GB of 80.
- No check was run and no PR was opened. The code stays on claude/hagen512 (914c66b) as the record.

**Next.**
- GMM done (spend: $22.03 posted for 2026-12-07 UTC, plus the 12-08 UTC hours, about $5, not yet posted; about $27 of the $35 cap); the fourth arm (exact inverse variance) waits for the human's budget.
- PR #23 merged (GPU suite 211 passed at defbf9e). Main now has MeanFlow as `noise_robust_mf` (#24, 8ca4149). New MeanFlow runs use it; the pilot branch claude/hagen-meanflow's `meanflow` objective is superseded (kept as the pilot's record). PR #22 was closed without merging (2026-12-08, no comment); the exact form stays on claude/inverse-variance.

**Needs you.**
- The MNIST positive-control timescale: 30k steps at fp32 is about $16 on Modal. Our pipeline has no verified from-scratch pixel success.
- The fourth GMM arm, exact inverse variance on claude/gmm-exact-iv 7407ece (CPU suite 62152520: 187 passed): about $5.7, plus $0.5 for its GPU tests.

**Dead ends.**
- MeanFlow with adaptive weighting (p = 1) on the checkerboard degrades with training (59157265).
- Exact iMF on the 2-D spiral: W2 ≈ 0.72 at 1 step for every lr and EMA tried (59281303).
- D = 512 spiral: nothing learned in 50k steps (59987798).
- W2S pilot arm A: patch-grid samples ($8.13); dataset dropped for Hagen.
- Hagen pilot at 512, patch 32: patch-grid samples.
- A 3k-step overfit can't discriminate: even MNIST fails it.

Full history (setup, jobs and SBATCH headers, FMD, W2S, Hagen prep, decisions): `git show 8e8cd75:research/experiments/ambient-flowmap/README.md`.
