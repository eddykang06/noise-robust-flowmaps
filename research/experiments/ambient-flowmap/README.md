---
status: running
result: "Hagen pilot failed (patch-grid samples); diagnosis: closed attention gates + EMA lag in short runs, and main's MNIST is still patch noise at 5k steps. GMM (8/15): adaptive weight 12x lower 1-step map error than plain; inverse variance lowest u_mse."
---

# ambient-flowmap

**Claim.** On the two-armed spiral with 25% of training points corrupted by noise of known level σ, noise-robust iMF (noisy points supervise the velocity only above their noise level, through an unbiased target) gives 1-step samples with lower W2 to the clean distribution than iMF that treats the noisy points as clean.

**Kill criterion.** Fixed before the first run (checkerboard, MeanFlow, energy distance): dead if, in at least 2 of 3 noise levels σ ∈ {0.1, 0.3, 1.0}, ambient MeanFlow's mean 1-step energy distance is not lower than the better of naive and clean-only MeanFlow by more than 2 SE over seeds 42–44, at matched forward passes. The human ruled (2026-11-10) that the spiral/iMF/W2 experiment runs without a kill criterion.

**Results.** GMM loss weighting (brief 2026-12-07), interim, 100k steps, 06188ba, mean ± SE over seeds (`gmm_summary.py`, records in `research/runs/ambient-flowmap.jsonl`):

| arm | n | map_mse@1 | map_mse@2 | u_mse |
|---|---|---|---|---|
| plain (norm_p 0) | 3 | 0.268 ± 0.002 | 0.068 ± 0.0002 | 0.385 ± 0.002 |
| adaptive (norm_p 1) | 3 | 0.022 ± 0.0001 | 0.031 ± 0.003 | 0.400 ± 0.004 |
| inverse variance | 2 (s44: 0.262, u 0.353) | 0.266 ± 0.004 | 0.062 ± 0.0004 | 0.351 ± 0.0005 |
| plain, clean data | 3 | 0.265 ± 0.003 | 0.045 ± 0.0005 | 0.313 ± 0.0007 |

Interim reading against the fixed prediction:
- (a) fails on the map metrics (adaptive far lower) and holds on u_mse (adaptive +0.015 ± 0.004).
- The plain clean control (3 seeds) has map_mse@1 0.265 ± 0.003, the same as on noisy data, so plain's 1-step map error is not caused by the noise. u_mse is 0.313 on clean data, against 0.385 on noisy. Adaptive-clean s42: map_mse@1 0.019, u_mse 0.408 (one seed; 2 pending).
- (b) inverse variance is within SE or below on every metric.

Caveat: arm 3 at 06188ba lets an example's own residual enter its weight (coefficient 0.01 / bin count). The exact, past-batch form is PR #22.

Hagen (Modal, all with figures in `figures/{hagen-pilot,patch-ladder,mnist-timescale}`):
- **Pilot** (ap-JO4e0uzmQ4ELXcJyModEiA): both arms give independent 32×32 patch blocks and fail the fixed criterion.
- **T1:** trained attn_scale is about 0.01, against 0.12 in the official ImageNet iMF.
- **T2, LayerScale 0.1, T3:** nothing overfits 8 tiles in 3k steps, MNIST included, on EMA (0.9999 keeps 74% of the init) or online weights.
- **MNIST** as on main is still patch noise at 5k steps (online FID 824).
- Spend: pilot $19.58 of $20; diagnostics about $9.4 of $10.

**Next.**
- GMM: the remaining 7 runs finish about 22:00; then gmm_summary.py gives the (a)/(b) verdict.
- PR #22 (inverse variance) and PR #23 (Hagen, x-prediction, dihedral, average, layerscale_init) await the human's merge.
- O2: the PR #23 GPU suite (62072290) and parity check (62072291) are queued for 2026-12-09.

**Needs you.**
- The MNIST positive-control timescale: 30k steps at fp32 is about $16 on Modal. Our pipeline has no verified from-scratch pixel success.
- The fourth GMM arm, exact inverse variance on claude/gmm-exact-iv 7407ece: about $5.7, plus $0.5 for its tests.

**Dead ends.**
- MeanFlow with adaptive weighting (p = 1) on the checkerboard degrades with training (59157265).
- Exact iMF on the 2-D spiral: W2 ≈ 0.72 at 1 step for every lr and EMA tried (59281303).
- D = 512 spiral: nothing learned in 50k steps (59987798).
- W2S pilot arm A: patch-grid samples ($8.13); dataset dropped for Hagen.
- Hagen pilot at 512, patch 32: patch-grid samples.
- A 3k-step overfit can't discriminate: even MNIST fails it.

Full history (setup, jobs and SBATCH headers, FMD, W2S, Hagen prep, decisions): `git show 8e8cd75:research/experiments/ambient-flowmap/README.md`.
