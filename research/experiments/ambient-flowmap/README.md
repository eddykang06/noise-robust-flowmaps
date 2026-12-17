---
status: running
result: "Hagen sweep at 100k, EMA weights: noise-robust run 3 beats clean-only run 2 at 1 step on FID (55.9 vs 79.3, 22x seed SD), OpenPhenom FD (4.53 vs 6.20) and pixel energy. At 2 steps the runs are level (FID 2.5x SD, under the bar); at 4-8 steps OpenPhenom favours run 2. No memorization (DINOv2 NN at the real-data baseline). Kill criterion undecided: run 1 (naive) not run."
---

# ambient-flowmap

**Claim.** On Hagen actin (8 clean + 72 noisy fields, 2×2-averaged 256 tiles), a MeanFlow U-Net trained noise-robustly with known σ (run 3) gives better few-step samples than one trained on the clean fields only (run 2) or on all fields as if clean (run 1).

**Kill criterion** (fixed 2026-12-09). At 1 and 2 steps, run 3 must beat runs 1 and 2 in FID or energy distance by more than 3× the sampling-seed spread. Otherwise the Hagen result is reported as negative.

**Results.**
- Setup: 100k steps, EMA weights, against all 7,651 clean test tiles. Final evaluation on 1,024 samples × seeds 42–44 (mean ± SD), plus one 10k-sample set (seed 42).
- Sources: research/runs/ambient-flowmap.jsonl. Code: training at main a2b411e, fd_openphenom at aae4124.

| steps | FID run 2 / 3 | FID at 10k, run 2 / 3 | fd_openphenom run 2 / 3 |
|---|---|---|---|
| 1 | 79.3 ± 1.1 / **55.9 ± 0.8** | 71.8 / **48.0** | 6.20 ± 0.08 / **4.53 ± 0.04** |
| 2 | 39.4 ± 0.9 / 37.2 ± 0.6 | 31.2 / **28.6** | 2.34 ± 0.05 / 2.32 ± 0.02 |
| 4 | 37.6 ± 1.4 / 37.8 ± 0.5 | 29.1 / 29.3 | **1.53 ± 0.09** / 2.07 ± 0.03 |
| 8 | 41.0 ± 1.1 / **37.0 ± 0.2** | 33.4 / **28.6** | **1.42 ± 0.10** / 2.13 ± 0.06 |

- Memorization: the median DINOv2 similarity to the nearest of the 3,414 clean training tiles × 8 symmetries is 0.88 for run 2 and 0.86 for run 3. The real-test-tile baseline is 0.885, with 0.07% above 0.95. Arrays: hf://eddykang06/noise-robust-flowmaps/ambient-flowmap/hagen-sweep/nn-baseline/.
- fd_openphenom validation passed: halves 0.020; FD rises strictly with noise and with blur; real noise 26.7.
- Run 3's 4–8-step plateau is slight softness: the lead's power spectrum shows a fine-scale deficit of −0.02 log10, against +0.30 for real noise.
- Run 3 was preempted once and resumed from 40k.
- Archive: every 10k checkpoint, scores, logs and grids are on hf://eddykang06/noise-robust-flowmaps/ambient-flowmap/hagen-sweep/run{2,3}/, all 66 files verified by size and sha256.
- Modal spend: $248.68 of the $275 cap.

**Next.** PR #30 (the metric set) is merged, squashed into main 9355540. Its six files are identical to the tested head 8d4e8cd. Main also carries #31 (CIFAR phantom control) and #32 (README), which touch data.py, training.py and the objectives; the combined main hasn't been suite-tested (about $1 on Modal, inside the cap).

**Lead request (2026-12-17): O2 suites for PR #35** (cleanup-notation fd1c2af, cloned to scratch; the branch is not changed).
- CPU: 63263010 ran out of memory at 11G about a third of the way through, with no test failures; resubmitted as 63264638, pr-cpu.sbatch (`--partition=short --cpus-per-task=4 --mem=32G --time=00:20:00`).
- GPU: 63263011, pr-gpu.sbatch (`--partition=gpu,gpu_quad --qos=gpuquad_qos --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:30:00`).

**Needs you.**
- Run 1, which decides the kill criterion. It can no longer finish before the 12-15 write-up, which reports the criterion as undecided pending run 1. Follow-up: O2 (80 GB A100), or Modal at about $97, over the remaining $26.
- Run 4 (σ from a predictor) on O2.

**Dead ends.**
- σ-predictor fit: timed out at 60 min; cancelled by the human.
- Paired denoising: both runs are about equal (+5.6 dB); dropped by the human. Record at c767f0e.
- Hagen DiT and imfDiT pilots: patch-grid samples.
- GMM: the adaptive weight reweights rather than corrects noise.
- Spiral iMF: exact W2 about 0.72 at 1 step regardless of lr and EMA.
- 512 px: cancelled.
- Full history (setup, jobs, snapshots, decisions): `git show 2ceff79:research/experiments/ambient-flowmap/README.md`.
