---
slug: ambient-flowmap
status: running
hypothesis: On the two-armed spiral with a quarter of the training points noisy, noise-robust iMF gives 1-step samples closer in W2 to the clean distribution than iMF trained on the same data as if clean.
kill_criterion: Ambient MeanFlow 1-step energy distance not below the better of flowmap-corrupt and clean-only MeanFlow by more than 2 SE (3 seeds) in at least 2 of 3 noise levels.
best_metric:
started: 2026-11-09
---

# ambient-flowmap

## Hypothesis

On the two-armed spiral with 25% of training points corrupted by noise of known level $\sigma$,
noise-robust iMF (noisy points supervise the velocity only above their noise level, through an
unbiased target) gives 1-step samples with lower $W_2$ to the clean distribution than iMF that
treats the noisy points as clean.

## Kill criterion

Fixed before the first run (checkerboard, MeanFlow, energy distance): the direction is dead if,
in at least 2 of 3 noise levels $\sigma \in \{0.1, 0.3, 1.0\}$, ambient MeanFlow's mean 1-step
energy distance is not lower than the better of naive and clean-only MeanFlow by more than 2 SE
over seeds 42–44, at matched forward passes. The human ruled (2026-11-10) that the first
experiment, on the spiral with iMF and $W_2$, runs without a kill criterion; this one does not
apply to it.

## Current state

**In short.** On the toy, noise-robust iMF trained on 75% clean / 25% noisy data matches clean iMF at
2 and 8 sampling steps for every $\sigma$ up to 1.0, Gaussian or uniform noise, while standard iMF
degrades with $\sigma$ (single seed). At 1 step no arm, clean included, is good: exact iMF's
one-step map is weak on this toy (Blocked on). The shared code is on main: spiral, MNIST and
ImageNet 256 (as iMF sets it up), class-conditional generation with guidance, FID-type metrics.
ImageNet is ready for real runs on GPUs with at least 40 GB. The next experiment awaits the human.

### FMD analysis (2026-12-03; jobs 61622946 download, 61624428 analysis)

- **Data** (Zhang et al., CVPR 2019; authors' Google Drive via yinhaoz/denoising-fluorescence; code MIT, no
  separate data license found; 8.4 GB): 12 setups (confocal BPAE ×3 stains, zebrafish, mouse brain; two-photon
  BPAE ×3, mouse brain; wide-field BPAE ×3) × 20 fields of view × 50 raw frames, 512 × 512, 8-bit grayscale PNG.
  Per field: `raw` (50), `avg2/4/8/16` (50 each, circular averages of consecutive frames, so not independent),
  `gt/avg50.png` = the rounded mean of the 50 raw frames (checked: within 0.5 levels). `test_mix`: 48 images
  per level (4 per setup from field 19).
- **Standard split:** field 19 of every setup is the test field (also all of `test_mix`); fields 1–18, 20 train
  and validate. Self-supervised work (PN2V; Khademi et al. 2021) reports confocal mouse, confocal zebrafish and
  two-photon mouse on raw frames, each setup trained separately.
- **Noise** (per field, temporal mean vs variance of the 50 frames, [0, 1] scale): confocal / two-photon fit
  Poisson-Gaussian well, a stable across fields (e.g. confocal mouse 0.0201–0.0204, Table 1 0.0194), b < 0 (offset).
  Wide-field does not (a, b 10–20× Table 1, only 45–82% of pixels unclipped): likely frame-to-frame illumination
  variance; I would leave wide-field out. Released calibration: Table 1 only (setup averages, including field 19);
  no per-image values.
- **Low counts, 8-bit:** confocal mouse ≈ 5 grey levels per photon, mean ≈ 17 levels, so ≈ 3 photons per pixel;
  the VST is only approximate there (residual Gaussianity report will show where). Saturation ≤ 0.2% of raw
  pixels per setup (max field 2.7%, zebrafish).
- **Mapping:** per setup, (a, b) fit on training fields only (never field 19); generalized Anscombe transform
  f(z) = (2/a)·sqrt(max(a z + 3a²/8 + b, 0)), then a fixed affine scale so data are O(1). Clean = `avg50` of
  clean fields (σ = 0 by default; σ_raw/√50 as an option). Noisy = raw frames (S = 1, σ_raw) of noisy fields;
  avgS optional with σ_raw/√S. Fields split clean/noisy by a seeded permutation (`data.clean_fields`), no field
  in both; field 19 test, field 20 validation. Training uses random 128 × 128 crops of 512 × 512 images.
- **Data-size caveat:** 19 training fields per setup, so very few distinct clean scenes; any generative
  metric will be noisy and memorization likely; pooling setups is an option.

### FMD vs W2S diagnostics (brief 2026-12-06; FMD 62011169, W2S 62016766; micro_diag.py)

Training fields only: FMD's 9 non-wide-field setups, fields 1–18 × 50 frames; W2S's 3 wavelengths, FOVs 1–80 ×
400 frames (its readme: 1–80 train, 81–120 test). GAT with each group's pooled (a, b); residual = frame minus the
mean of the other frames (std 1 if the GAT stabilizes). Ranges are over groups. `figures/micro-diag/{fmd,w2s}.json`
and `{fmd,w2s}-diagnostics.png` (mean–variance fits, QQ after GAT, bleaching curves).

| item | FMD (9 setups) | W2S (3 channels) |
|---|---|---|
| 1 noise fit | Poisson-Gaussian R² 0.994–0.9997; a CV over fields 0.4–6.6%; dark offset | R² 0.9995–1.0; a CV 0.9–2.3%; offset ≈ 104 codes |
| 2 clipping | no zeros; saturated 0–1.3% of pixels; fit uses ≥ 98.7% | none; fit uses 100% |
| 3 Gaussianity after GAT (weighted) | median ≤ 0.08–3.4 photons/pixel (offset removed); residual std 0.45–0.97; skew −0.28 to 1.3; excess kurtosis −0.22 to 5.9 (zebrafish); std 0.36–0.47 below 1 photon | median ≤ 0.8–3.3 photons (offset removed); std 0.80–0.91 (≈ 1.0 above ~4 photons); skew 0.15–0.32; kurtosis 0.12–0.55 |
| 4 spatial corr. (lag 1–2) | horizontal 0.05–0.12 (scan), vertical ≤ 0.05 | ≤ 0.008 both directions |
| 5 temporal | bleaching ≤ 10%/50 frames; frame-mean fluctuation 1.4–98× shot noise (two-photon 43–98×); drift ≤ 0.94 px | bleaching ≤ 2%/400 frames; fluctuation 23–29×; drift 0.04 px; consecutive corr. ≈ 0 |
| 6 clean reference (weighted) | avg50 noise 5–7% of signal (zebrafish 16%); bleach bias ≤ 16%; drift blur ≤ 0.9 px | avg400 noise 0.8–0.9%; bleach bias ≤ 0.9%; drift 0.04 px |
| 7 real noise levels | raw frame only; avg2–16 overlap (not disjoint); 50 frames allow few disjoint averages | avg1 = frame 249, avg2–16 nested first frames (not disjoint); 400 frames allow our own disjoint averages |
| 8 scale | 18 train fields × 9 setups, 512² (16 crops of 128² each) | 80 train FOVs × 3 channels, 512² (16 crops each) |
| 9 one σ per image | region CV 0.003–0.16 (zebrafish 0.35); photon-bin std ratio 1.0–2.6 | region CV 0.07–0.14; photon-bin ratio 1.1–1.25 |
| 10 calibration | fields 1–3 → rest: std Δ ≤ 0.04; a ±20% → σ ±15–25% (+45% low-photon) | fields 1–3 → rest: std Δ ≤ 0.004; a ±20% → σ +15–35% / −25–30%, kurtosis up to 3.7 |

**Correction (2026-12-07, check 62030332):** the photon counts first reported (W2S 8.4–11, FMD 0.24–4.6) were m/a,
which counts the camera's dark offset as photons (W2S ≈ 104 codes ≈ 7.6 photons; FMD 0.15–1.1). Offset removed
(−b/a; an upper bound, as read noise makes the true offset larger), the medians are W2S ≤ 0.8–3.3 and FMD
≤ 0.08–3.4. This also explains W2S's residual std < 1: the noise model holds (measured variance / (a m + b) =
1.00 ± 0.01 above ~2 true photons, 1.06 just below; unchanged after removing the per-frame gain), but most W2S
pixels are dim background where the GAT does not stabilize (std 0.6–0.8 below ~2 true photons, 0.95–1.0 above).

**W2S per-frame gain (62038567, w2s_gain.py; lead):** offset-removed signal, gain fitted on bright pixels per frame. Std 3.1–4.0% (1–99%: 0.92–1.09), mostly jitter (detrended 3.0–3.1%; lag-1 −0.20 to 0.24); channel 0 also drifts −8.7% over 400 frames (bleaching). Share of per-pixel temporal variance: median 0.5–1.0%, worst FOV ≤ 5.3% on bright pixels; cross-channel correlation 0.05–0.16. Negligible next to photon noise: left uncorrected.

**W2S tiles (62040787, w2s_tiles.py; lead's spec so far):** validation FOVs 22, 41, 50, 66; clean FOVs 2, 13, 39, 48, 49, 61, 71, 78 (seed 0); 68 noisy. 64² tiles: clean 14,400 (1,800 positions × 8), each noisy k 122,400, validation 256, test 2,560. The background filter (3 × the noise-model std of a background tile mean) drops 0% of clean, validation and test tiles and ≤ 0.05% of noisy ones: its tolerance (≈ 0.02 codes on the averages) is far below the real tile-to-tile background variation, so visibly empty tiles are kept (`figures/micro-diag/w2s-tiles.png`).

**W2S Otsu filter (62041162; lead's corrected rule):** per-channel Otsu on the 76 training FOVs' tile means: 192.5 / 216.0 / 180.5 codes. Kept (dropped): arm A 6,600 of 14,400 (54%), arm B 44,488 of 136,800 (67%), noisy k = 1–8 ≈ 38,000 of 122,400 (≈ 69%), validation 62 of 256, test 815 of 2,560. Borderline dropped tiles still show dim structure (`figures/micro-diag/w2s-tiles.png`): Otsu separates bright cells from the rest, not empty background.

**W2S filter m0 + 3 s (62041766; lead's rule replacing Otsu):** thresholds 110.6 / 119.6 / 115.4 codes (mode 107.8 / 112.2 / 111.8, s 0.96 / 2.48 / 1.18). Dropped: A 4.5% (13,752 kept), B 10.4% (122,520), noisy k = 1–8 10.7–11.3%, validation 22.3% (199), test 5.7% (2,415). Cut sweep over c in {1, 2, 3, 5, 8} and a p95 statistic: 62042658.

**W2S scale (`figures/micro-diag/w2s-fields.png`, 62044057; by eye):** cells fill most of the 512-px field (FOV 002: ≈ 400 × 150 px); nucleus ≈ 150 × 100 px; channel 0 mitochondria (≈ 5–8 px wide, 20–60 px long), channel 1 a fine filament network (2–4 px), channel 2 actin (stress fibres, filopodia). A 64-px tile holds a few filament or mitochondrion segments, not a cell or nucleus; 128 px holds part of a nucleus. Pixel size: not in the W2S main paper (supplementary not checked); channel-to-wavelength mapping assumed 0/1/2 = 488/561/640 nm.

**Recommendation: W2S as the main microscopy dataset; FMD secondary.** The deciding item is the clean reference
(6): W2S's is ~10× less noisy, with negligible bleaching bias and drift. On Gaussianity (3) both are photon-starved
at the median after the correction; W2S's kurtosis stays ≤ 0.55 against FMD's up to 5.9 (zebrafish), and its
residual std is comparable to FMD's other setups. W2S's noise is also spatially white (4), and one σ per image
fits (9). Caveats: (i) at ≤ ~2 photons the GAT under-stabilizes on both datasets, so σ from GAT residuals is low
there: score the σ estimator on brighter pixels or in a model that keeps Poisson statistics; (ii) frame-to-frame
global intensity fluctuates 23–29× the shot-noise expectation (frame gain std 0.6–2%); (iii) one noise level per
channel, so σ diversity must come from our own disjoint averages of the 400 frames; (iv) widefield only. If FMD is
kept, drop zebrafish (≤ 0.08 photons/pixel).

### W2S replacements: Hagen 2021 vs EMDiffuse (lead, 2026-12-07; jobs 62046218 download, 62047409 Hagen, 62048707 EMDiffuse)

Hagen et al. 2021 (GigaDB 100888, CC0): the paper's 20x widefield dataset 3 is GigaDB folder 04 (actin and mito,
100 high/low-SNR pages each, 2048², uint16; other subsets: 01/02 60x noise levels 1–2, 03 confocal, 05 nucleus,
06 membrane; raw total 12.3 GB). EMDiffuse (Zenodo 8136295, 5.24 GB): brain SEM, 70 train + 3 test regions, 1768 × 2048,
9 acquisitions per region (`2w_01–03`, `4w_04–09`; the least noisy, `4w_09`, is the clean reference); Heart, Liver, BM
not used. `figures/candidates/{hagen,emdiffuse}-{crops,pairs}.png`, `{hagen,emdiffuse}.json`.

| criterion | Hagen 20x (actin; mito) | EMDiffuse brain |
|---|---|---|
| 1 fields | 100 two-channel fields (actin vs mito same-field corr. 0.86, other fields 0.07); some overlap: 42 of 4,950 field pairs with phase-corr. peak > 0.1 (max 0.70) | 73 regions (70 train / 3 test as released); no overlap (max peak 0.013) |
| 1 crops (non-overlapping 256²) | 64 per field (≈ 13× W2S's pixel area); test 20 fields = 1,280; clean 5/10/25% of 80 = 4/8/20 fields = 256/512/1,280 crops; background share unmeasured (many empty crops) | 48 per region; test 3 regions = 144; clean 5/10/25% of 70 = 4/7/18 = 192/336/864 |
| 2 scale | 325 nm px (paper, not re-checked); by eye cells 200–400 px, nuclei 40–60 px: 256² holds whole cells | pixel size unmeasured; dense tissue (mitochondria ~50–150 px, synapses): every crop structured |
| 3 clean vs noisy SNR | actin 30 vs 2.2 (noisy shows clear actin); mito 23 vs 0.2, and the residual is structure (lag-1 0.97): mito pairs inconsistent | clean itself 3.7; noisy 0.2–1.0; `2w` series different field or scale (shifts 21–104 px, R² 0.06) |
| 4 noise model | actin: Poisson-Gaussian R² 0.93; after GAT std 0.84 (dim) / 0.89 (bright), kurtosis 0.2 / 0.5, normality rejected; residual lag-1 0.33 (rescale artefact; noise white, 62050141); one σ per image (block CV 0.04); shift ≤ 0.1 px; rescale α ≈ 0.033, β ≈ 99 | not Poisson-Gaussian: variance falls with signal (a < 0 in every pair), GAT not applicable, Gaussianity after VST unmeasured; `4w` shifts 7–12 px |

**Hagen actin lag-1 0.33 explained (62050141, hagen_lag.py; `figures/candidates/hagen-nps.png`):** the noise is white (low-exposure background, 2–37% of each field: lag-1 h/v 0.025/0.019, lag-2 0.018/0.015, all ≤ 0.04; flat spectrum, high/low-frequency power 0.95; a weak row/column pattern, 2× power on the axis lines). The residual's correlation is signal mismatch: on bright pixels lag-1 0.29 = lag-2 0.29 (no decay with lag) even with α, β fitted on bright pixels; 0.03 on background. So it is a rescale (signal-model) artefact, not correlated noise. The high-exposure background's 0.27 (also flat with lag) is faint real signal, not camera noise.

**Hagen actin long vs short exposure (62057674, hagen_exposure.py):** saturation negligible (≤ 0.0004% of pixels; 0.03% of 256² tiles). Relation short ≈ 0.030 × long, intercept ≈ 0, but bent (mid-bright deciles −10 to −13% off the line; dim deciles unreliable). Distribution after the best linear rescale: quantiles within 0.7% of the dynamic range up to q0.8, up to 4.4% at q0.999: a small real shift in the brightest tail, not saturation.

**Recommendation: Hagen 20x actin** as the W2S replacement, with mito as a clean-only second channel or dropped:
13× W2S's pixel area, 256² crops hold whole cells, registered pairs, near-Gaussian after GAT, one σ per image.
Caveats: overlapping fields must be de-duplicated; empty crops need the background filter; the residual lag-1 0.33
is a rescale (signal-model) artefact, the noise itself is white (62050141, below); mito low-SNR images are unusable
as noisy samples.
EMDiffuse fails criterion 4 (non-Poisson-Gaussian noise, noisy clean reference, registration needed).

### M4Raw analysis (2026-12-03; jobs 61622990, 61624029; one training exam, 2022061003)

- **Data** (huggingface.co/datasets/mylyu/M4Raw_brain v1.6.0, CC-BY-4.0, byte-identical to Zenodo 8056074):
  0.3 T, one 4-channel head coil, healthy volunteers. Per exam and contrast, R repetitions of 18 axial slices,
  `kspace` [slice, coil, FE, PE] complex64 on a 256 × 256 grid, `reconstruction_rss`, ISMRMRD XML header.
  R = 3 (T1w, T2w), 2 (FLAIR) in train/val/motion; 6 / 4 in test. Official subject-disjoint splits: train 128
  subjects (1,024 files), val 30 (240), test 25 (400), motion 25 (200); `metadata/subjects.tsv` is authoritative.
- **No noise prescan or noise fields** in the header. Acquired PE lines 30–224 (195; T1w/T2w), 29–226 (198;
  FLAIR), contiguous and centred on k = 0; the rest are zeros.
- **Noise** (background outside the head, threshold from the noise floor of FE rows 0–15): coil covariance
  Ψ diag ≈ [28.3, 20.0, 31.7, 29.1], max coil correlation 0.25, the same in every repetition and contrast.
  Whitening gives identity covariance, real/imag variance 0.50/0.50. Adjacent-pixel noise correlation along PE:
  0.28 with zero-filling, 0.006–0.016 reconstructing only the acquired lines (also in the centre 192 × 192 crop);
  along FE 0.01–0.02.
- **Not stationary along FE:** noise power rises from ≈ 24 to ≈ 31 across the image (std ±7% over the crop),
  with a roll-off to 17 in the outermost 16 rows. Proposed: divide by the per-FE-row noise std (measured once
  from background, pooled over training scans) so noise is uniform; a fixed linear rescaling.
- **Repetitions differ by more than noise.** Each repetition differs from the first by a per-slice, per-coil
  complex scale (|s| 0.73–0.85, phase 17°–172°, constant within a slice to ±1.6°), while the noise level is
  identical, so the scale is a signal change. After aligning that scale, the difference still has 1.5–1.9×
  the background power inside the brain: not noise-like (residual motion or physiology). So the aligned
  repetition average is a lower-noise image of a slightly different signal, not the noisy images' clean x.
- **Mapping as built:** acquired-lines reconstruction, whitening by Ψ (per scan, from background), unit-noise-gain
  coil combination (weights from the aligned average), FE-profile normalization, centre crop 192 × 192, 2 channels
  (real, imaginary); per-scan intensity scale c, so σ = 1/(c√2) per real channel for a single repetition and
  σ/√R for the aligned average.

### Setup

**Data.** A two-armed spiral of $n$ points, each coordinate of unit variance, arms about 0.67
apart:

$$
\theta = 3\pi\sqrt{U},\ U \sim \mathcal{U}[0,1], \qquad
\rho = \theta + 0.1\,\xi,\ \xi \sim \mathcal{N}(0,1), \qquad
x_{2\text{D}} = \pm\,\frac{\rho\,(\cos\theta,\ \sin\theta)}{4.71}
$$

It is observed in $D = 64$: padded with zeros and rotated by a fixed random orthogonal $Q$
(`src/embed.py`), $x = Q\,(x_{2\text{D}}, 0, \dots, 0)$. Exact iMF never sees $t$; in 64-D the
network can read $t$ from the noise off the plane.

**Corruption.** Each point stays clean with probability 0.75; otherwise it is observed as
$y = x + \sigma\eta$ with $\eta \sim \mathcal{N}(0, I_{64})$ (Gaussian) or
$\eta \sim \mathcal{U}[-\sqrt3, \sqrt3]^{64}$ (uniform, same variance). One $\sigma$ per run.

**iMF.** An MLP $f_\theta(z, h) = (u, v)$, $h = t - r$, from the official iMF parts (width 256,
4 shared blocks, a $u$-head and a $v$-head of 2 blocks each; `src/models/mlp.py`); it never
receives $t$. Per step, on a batch of 1024:

1. $a, b \sim$ logit-normal$(-0.4, 1)$, $t = \max(a,b)$, $r = \min(a,b)$; $r = t$ for half the batch.
2. $e \sim \mathcal{N}(0, I)$, $z = (1-t)\,x + t\,e$, $v_t = e - x$.
3. $v_c$ = $v$-head of $f_\theta(z, 0)$, no gradient.
4. $u, v$ from $f_\theta(z, t-r)$ and $\frac{du}{dt} = \partial_z u\, v_c + \partial_t u$ by one JVP.
5. $V = u + (t-r)\,\operatorname{sg}[\frac{du}{dt}]$.
6. $\mathcal{L} = \mathbb{E}\big[\lVert V - v_t\rVert^2 + \lVert v - v_t\rVert^2\big]$, plain squared error (`norm_p = 0`).
7. Adam, lr $10^{-4}$ (100-step warm-up), $\beta = (0.9, 0.95)$, EMA 0.9999, 100k steps, fp32.

Standard iMF ("naive") uses the noisy $y$ as if it were $x$.

**Noise-robust iMF** changes steps 2 and 6 for a point with noise $\sigma$ (both reduce to iMF at
$\sigma = 0$). It adds only the missing noise and uses an unbiased target:

$$
c = \frac{\sigma^2 (1-t)^2}{t^2}, \qquad
z = (1-t)\,y + t\sqrt{1-c}\;e, \qquad
\hat v = \sqrt{1-c}\left(1 + \frac{c}{(1-t)(1-c)}\right) e - y,
\qquad \mathbb{E}[\hat v \mid z] = \mathbb{E}[e - x \mid z]
$$

A noisy point contributes only when $t > \sigma/(1+\sigma) + 0.05$ (the margin because
$\operatorname{Var}[\hat v]$ grows like $1/(1-c)$). Plain squared error is required for the
unbiased target to give the right minimiser. The target assumes Gaussian noise, so uniform noise
tests it off-model.

**Sampling and metric.** $k$ steps on $t_i = 1 - i/k$ from $z \sim \mathcal{N}(0, I_{64})$:
$z \leftarrow z - (t_i - t_{i+1})\,u_\theta(z, t_i - t_{i+1})$, EMA weights, $k \in \{1,2,3,4,8\}$.
$W_2$ in 64-D between 4096 samples and 4096 fresh clean points, exact by linear assignment
(`wasserstein2_full`). It splits exactly into an in-plane part and the mean squared distance from
the plane: $(W_2^{64\text{D}})^2 = (W_2^{\text{plane}})^2 + \mathbb{E}[\operatorname{dist}^2]$.
Evaluation differs across GPU types by up to 0.012.

### Code on main

- **Real data** (c7ddd3e, 6147a1b): MNIST and ImageNet 256 latents, FID, precision, recall, IS.
  Per-step GPU memory (60706992): MNIST patch 4 at batch 64 = 17.2 GiB; ImageNet patch 2 at
  batch 32 = 29.6 GiB. MNIST runs at about 1.2 s per step (50k steps ≈ 17 h).
- **Class-conditional generation** (a34ba56, thresholds 1fdefbe): guided noise-robust iMF with target
  $\hat v + (1 - 1/\omega)(v_c - v_u)$; spiral arms as classes 0 and 1 with an `arm_accuracy`
  metric; `sampler.omega` a list, scored as `<metric>@<steps>_w<omega>`; class-balanced reference
  labels.
- **ImageNet as iMF does it** (c6539c5, README 6817950): SD-VAE ft-MSE posteriors from
  `ChocolateDave/imagenet-256-sd-vae-latents` (1,281,167 train, 50,000 val), iMF's per-channel
  normalization, a fresh latent $x + x_\text{std}\,\epsilon$ each step, no flips; corruption added
  once to the normalized mean.

**Checks.** Every change to main was verified bitwise against the previous main on all nine
spiral cases (unit fingerprints, training sets, references, 50-step training), with only intended
fields differing:
- consolidation 60632190 (CPU), 60636197 (GPU);
- real-data pipeline 60639921, 60641517 (CPU), 60707401 (GPU);
- conditioning 60841856 (CPU), 60842135 (GPU);
- ImageNet setup 60846014 (CPU), 60846098 (cache verification), 60846467 (real-data GPU).

The cache verification matched our PyTorch ft-MSE encoding (correlation 1.000000, std to 2e-5),
confirmed labels against the raw validation shard, and found normalized train latents with mean
−0.001 and std 1.000. The real-data check trained 50 steps on 2,048 images (1,022 noisy at
$\sigma = 0.5$) and decoded its reference images as real ImageNet pictures of classes 0–7 in
order.

GPU check 60842135 trained conditional iMF and noise-robust iMF for 4,000 steps on the spiral. Arm
accuracy was 0.67–0.68 at 1 step and 0.84–0.87 at 2 steps ($\omega$ = 1, 2); ignoring labels
would give 0.50. My original threshold of 0.9 was unreachable: spiral points blurred to the
samples' in-plane $W_2$ cap accuracy at 0.919 for $W_2$ 0.171 and 0.858 for 0.197, and the 2-step
samples sit at $W_2$ 0.20–0.25. The thresholds are now 0.6 at 1 step and 0.75 at 2 steps
(main 1fdefbe).

### Decisions by the human

- 2026-12-07: CIFAR PR **#20** opened (claude/cifar-imf, 84a203c): iMF only, MeanFlow removed; full run extrapolated
  from the Modal smoke: 8 × H100 ≈ 5.6 h; 8 × L40S ≤ 28 h (fp32 bound); A100 ≈ 10–17 h (estimate). No run until the human approves.
- 2026-12-07: loss weighting on a toy with an exact flow map (human, brief): branch claude/loss-weighting
  (e49a4bf): gmm dataset (closed-form v, RK4 flow map, exact_scores added by evaluate) and objective.weighting:
  inverse_variance (off by default); CPU suite 62074991. Runs: Modal L4, 5 arms × seeds 42–44 (15 runs, cap $35,
  human); mean ± SE against the fixed prediction.
- 2026-12-07: Hagen module on claude/x-prediction (a5f90ef: lazy Tiles, overlap-aware split, GAT, foreground filter,
  configs/hagen.yaml); CPU suite 62074879; noisy-filter calibration vs the clean pair and GAT floor: 62074471.
- 2026-12-07: Hagen 20x actin at 512² replaces W2S (human, brief): one data module + x-prediction (patch 32) in one
  PR; pilot A (10% clean, memorization) and B (all 80 clean, learnability), 1 × H100 each, cap $20. Foreground
  filter: keep a tile if ≥ f of its pixels exceed m0 + 3s (f picked from 10/25/50%, default 25%). Lead review:
  train.dihedral approved (note: 90° rotations swap the weak sCMOS row/column patterns: harmless, not exactly
  i.i.d.); tiles are cropped per batch from the stored fields (kept positions only), not materialized. Input
  scaling: one global affine map after GAT, the clean train fields' 0.5–99.5th percentiles to [−1, 1], σ scaled alike.
- 2026-12-07: x-prediction (brief, human): W2S input-scaling check 62072170; `model.prediction: x` on branch
  claude/x-prediction (d8306cc, off by default); checks 62072289 (CPU), 62072290 (GPU), 62072291 (parity vs main
  2971f40). Then arm A on Modal from that branch, only the prediction changed (≈ $7, cap $10, 1 × H100).
- 2026-12-07: package layout refactor (brief): src/nrfm, scripts/eval, scripts/tools, configs/cifar10/ folded into
  its config; branch claude/pkg-layout (3aaa829). CPU suite 176 passed, 14 skipped, run ids unchanged (62058721);
  GPU suite 189 passed + 1 test-subprocess path failure (62057986), fixed in conftest, rerun 31 passed (62058720);
  bitwise parity vs main e833c30 and old run dir + labels file load (62058900). **PR #21 merged** (branch deleted); lead review: no
  issues. Keep .wt/cifar-cleanup (old layout, 96ba33e) frozen until the queued smoke 62030696 has run: it is that job's code tree.
- 2026-12-06: real-data scope (human, brief): minimal: one dataset (W2S if the pilot passes, else Hagen 20x), one clean
  fraction, arms clean-only / naive / noise-robust / all-clean, one run each; no sweeps.
- 2026-12-06: microscopy dataset is **W2S only** (human, brief); FMD's pipeline stays but is not reported.
- 2026-12-06: Modal smoke (2 × H100, ~$4, cap $10) relayed by the lead as human-approved; not in the brief, so
  confirmation asked of the human before spending. Script ready: modal_smoke.py + ddp_check.py (not run).
- 2026-12-06: CIFAR spec replaced (brief, human go): iMF only, MeanFlow removed; branch claude/cifar-imf off main
  (claude/cifar-cleanup kept local as a record). Extra checks: GPU suite, bitwise single-GPU parity vs 5c634b0.
  Never touch the teammate's branch kondylisjg.
- 2026-12-06: CIFAR PR resumed (brief): cleanup kept; add configs/cifar10.yaml on noise-robust iMF (iMF-B/2, pixels,
  unconditional, norm_p 0, tf32, budget 100k steps x 256), settings as overrides in configs/cifar10/README.md, a
  2-GPU smoke; no real run until the human approves the measured cost. The run-id "collision" I reported is not one:
  the classifier writes under its own slug and classifier id, so no shared directory (now tested: distinct slugs).
- 2026-12-06: CIFAR-10 decisions (human, brief): norm_p 0 in every CIFAR config (divergence report an open risk), TF32 by
  opt-in and deterministic false / compile true stay; run_all.sh, prepare_data flags, licence still undecided.
- 2026-12-06: CIFAR-10 cleanup of #17 (brief): ambient_mf → noise_robust_mf (alias kept), reuse imf helpers, augmentation
  docs, atomic write_manifest, behaviour-preserving tests; one PR off main (branch claude/cifar-cleanup). FMD/W2S keeps
  priority.
- 2026-12-06: FMD vs W2S data diagnostics (brief): items 1–10 on training fields only, no training, no change to
  main; σ will come from our σ estimator, so weigh clean-subset quality (6) and post-transform noise shape (3)
  most, plus one-σ-per-image homogeneity (9) and calibration transfer/sensitivity (10). W2S's 240/120 split has
  no published indices: fields 041–080 used (training under either contiguous reading).
- 2026-12-06: the method is noise-robust iMF (`noise_robust_imf`) everywhere; `ambient_imf` stays only as a load
  alias (human). On main as a fast-forward without a PR (human): 471de4b..ac8f956, CPU 61990900 (158 passed).
  Run ids before the rename (e.g. ambient_imf-s42-…) name the same objective.
- 2026-12-04: run the #12 IS-gap checks and match iMF's eval setup as far as possible; leave it if a clear,
  unfixable explanation emerges (human). Our implementation stays in PyTorch; iMF's JAX code runs only in the
  separate imf-gpu env for reference.
- 2026-12-03: nn_similarity in final_eval approved (lead): references (a) clean training subset, (b) pre-corruption
  signals of noisy points when corruption is synthetic; FMD (a) only; quantiles + fraction above threshold per
  reference; per-sample arrays saved; separate overlay plot. ImageNet: raw train images via real("train") with a
  one-time DINOv2 feature cache keyed by the reference's provenance; clean-subset rows by index. Start after #11
  merges. PR #12's IS note stays until the human decides.
- 2026-12-03: no Slurm emails (human): `--mail-type` removed from every job script here, never set on submit.
- 2026-12-03: fp32 everywhere, no autocast, no TF32 (human): set `allow_tf32 = False` for cuda matmul and
  cuDNN once, in one shared place used by training and the σ estimator, in the corruption-refactor PR, with a
  unit test; the CNN estimator's convolutions change from TF32 to fp32 (note in the PR).
- 2026-12-03: M4Raw / MRI on hold (human): analysis stays in the note; no M4Raw code, jobs or PR until the
  human decides. Continue PR A, FMD, nn-similarity, corruption pipeline.
- 2026-12-03: the human merges every PR (standing rule): open PRs and send the lead the links; never merge,
  even where an older brief section allowed it.
- 2026-12-03: reporting scope (human): toy (with theory), ImageNet, FMD, M4Raw; MNIST stays in code, not
  in reports. Data pipelines interface only through `DATASETS` and `Batch` (per-sample σ); anything that
  does not fit is flagged to the lead, not special-cased.
- 2026-12-03: data-pipelines PR (brief): FMD fluorescence microscopy and M4Raw 0.3 T MRI, one PR off main;
  analyses first, sent to the lead; lead reviews before merge. One PR per dataset is fine (lead).
  FMD 50-frame averages are clean, σ = 0 by default; calibrated σ_raw/√50 as a data option (human).
  M4Raw: reconstruct only the acquired PE lines, then crop (e.g. centre 192×192), no padding (lead).
- 2026-12-03: one general corruption pipeline (brief): build returns clean data, build_dataset corrupts;
  clean_frac + ordered ops (`additive`, `blur`); Batch flag for non-Gaussian ops; after PR A. Settled (human,
  via lead): build returns the observed Batch (σ = 0 where clean); real-noise datasets require corruption none
  (assert unless all σ are 0). Reversed (human): torchvision added to nrfm (0.29.1+cu126, paired with torch
  2.14.1+cu126; job 61624090) and to requirements.txt in the corruption PR; blur tested directly against it.
- 2026-12-03: M4Raw (lead): align repetitions (per slice/coil complex scale) before averaging or differencing;
  the analysis must show whether the aligned difference is noise-like (zero mean, no structure).
- 2026-12-03: nearest-neighbour similarity (`nn_similarity`, DINOv2 / raw features, cosine, exact search)
  is the PR after PR A merges; order stays PR A, FMD, M4Raw, then this (brief).
- 2026-12-03: general final evaluation, ImageNet to iMF's protocol (brief): per-dataset `final_eval:` config,
  `final_reference(cfg)`, `scripts/final_eval.py`; parity bars fixed in advance (ADM's TF evaluator vs ours:
  FID ±0.1, IS ±1%, P/R ±0.01; decoding vs iMF's; official iMF-B/2 1-step FID-50K within 2%; robustness).
  Two PRs (human): A = code + bars 1, 2, 4; B = bar 3 (iMF checkpoint). Lead reviews each before merge.
  Found: iMF released `iMF-B-2.pth` (FID 3.39 paper / 3.37 repo at ω 8, interval [0.4, 0.65]) and scores
  FID against its own ImageNet-train statistics (`imagenet_256_fid_stats.npz`), not ADM's npz; its uint8
  conversion is clip(127.5x + 128) truncated (ours now matches).
- 2026-12-01: baselines are optional (interns/README.md); results compare against what the brief asks.
- 2026-12-01: invariants approved (human): data at t = 0, noise at t = 1; exact iMF with an
  auxiliary v-head; the corruption schedule in `src/corrupt.py`; fp32. No Hugging Face repo for now.
- 2026-12-03: end-to-end check of the σ pipeline on main b87adfe (brief): estimate, then oracle and plug-in 5k
  updates each; pass if no errors, labels accepted, distinct run ids, plug-in W2 within 10% at 2 and 8 steps.
- 2026-12-03: σ estimator is infrastructure (human): PR #7 merged after midnight (main b87adfe), patience 20;
  no further tuning unless a dataset's reported error is poor. Focus returns to theory and flow-map training.
- 2026-12-03: σ estimator trains to convergence (brief): fixed validation set, best EMA weights, plateau
  stop (eval every 1k, patience 5, 1%, 5k–200k steps); one PR, merged only after the lead's review.
- 2026-12-03: hardening merged: PR #5 (main e8443f1, merged from the human's account before the review fix) and
  follow-up PR #6 (main 68fec21: ImageNet generator train.steps restored to 100000, estimator 50000; every
  config's run id pinned to main's), merged by this agent after the lead's review.
- 2026-12-02: no strict accuracy bar for now, push the setup (human). Estimator: EMA of its weights (0.999)
  scores and labels, 50k steps by default (human, via the lead; replaces the 100k default).
  Uncertainty mode stabilized (s = softplus + 0.01; it diverged to NaN on an RTX 8000).
- 2026-12-02: project framing adopted (human; `framing.md`, verbatim): ambient training in σ; unknown σ is
  exact posterior sampling; estimated in t = σ/(1+σ) (categorical posterior + EM for the noise-level
  distribution); nearly free in high D. Draft paper sections in `paper-sigma-sections.tex`, for the lead.
- 2026-12-02: verify and harden the σ estimator on main (brief): bitwise checks, full-length bars, label
  fingerprint, config error and README, estimator registry (mlp, cnn); one PR, merged after all bars pass
  and the lead's review.
- 2026-12-02: σ estimator ported to main (brief): PR #4, merged by this agent as the brief authorized
  (main 0c90585); only a smoke check ran (human: speed first).
- 2026-12-02: framing (human): a general plug-in for any teacher-free flow map (ambient target on the
  velocity/diagonal term; self-consistency terms unchanged); MeanFlow/iMF is the instance we run.
- 2026-12-02: next (brief, eddy 110e79f): σ-estimator robustness, then 50% clean (100k updates, evaluated every
  10k, W2 plus in-plane precision/recall at r = 0.05), seed 42 only; three arms, no clean-only (human). A
  clean-count sweep follows only if the oracle recovers the spiral.
- 2026-12-01: next experiment (brief, eddy 847819b / ac0270e): unknown σ with a separate estimator. Quick
  pass first: D = 64, n = 100k, 25% clean, σ² ~ U[0, 1]; oracle / plug-in σ̂ / naive, seed 42, 50k updates.
- 2026-12-01: no robotics in this direction (brief); the robotics redirect and Push-T proposal are dropped.
- 2026-12-01: the project moved to research-interns: rules in `interns/AGENTS.md` and
  `interns/README.md`, jobs through `interns/bin/submit`, `interns/bin/news` each turn. This
  note and the runs file stay under `research/` (brief, Paths).
- 2026-12-01: all compute caps in the submit gate lifted (now `interns/ri.conf`) (time, GPUs, memory, nodes,
  job count; eddy fdec8e1); DESC, `--time` and `--mem` stay required. A throughput job costs
  a full ImageNet run.
- 2026-11-27: the ambient-protein / AlphaFold-database question is dropped. The README is to be
  concise and readable for others (asked 2026-11-26).
- 2026-11-26: class-conditional generation as iMF does it; ImageNet in the standard iMF setup.
- 2026-11-25: only the data and training pipelines need to work for now, not MNIST quality.
- 2026-11-24: shared code consolidated on main (spiral only, behaviour verified unchanged).
  Real-data pipeline built on main.
- 2026-11-23: sweep at $n = 100{,}000$, all eight $\sigma$, seed 42 only; speed of iteration
  first.
- 2026-11-20: $W_2$ in 64-D is the metric for everything; strong-noise sweep up to $\sigma = 1.0$.
- 2026-11-19: 75% clean, one $\sigma$ per run ($\sigma^2 \sim \mathcal{U}[0,1]$ per point was too
  strong); $D = 64$; figures in matplotlib (`figures.py`).
- 2026-11-18: 100k steps; observe the spiral in $D$ dimensions (Pixel MeanFlow toy,
  arXiv 2601.22158 Sec. 5).
- 2026-11-11: exact iMF (the network does not see $t$).
- 2026-11-10: plain squared error; spiral keeps its radial jitter; the spiral experiment runs
  without a kill criterion; job emails at start and end; `--mem` about 1.5× the measured peak.

### Jobs

GPU header unless noted: `--partition=gpu,gpu_quad --qos=gpuquad_qos --gres=gpu:1
--cpus-per-task=2` (`--mail-type=BEGIN,END` until 2026-12-03, none since), plus `--exclude=compute-g-17-168` from 60246613 on
(60246388 hit an uncorrectable ECC error there). CPU jobs: short partition, 4 CPUs.

| job | what | script | `--mem` / `--time` | ran |
|---|---|---|---|---|
| 60187230/34/87/88 | fixed-σ sweep, $n$ = 10k | `sweep.sbatch` (8 CPUs) | 6G / 2:30 | 1 h 35 – 1 h 53 |
| 60207440–43 | strong-noise sweep, $n$ = 10k | `sweep.sbatch` (8 CPUs) | 7G / 2:30 | 1 h 43 – 1 h 56 |
| 60204483, 60224909 | re-score both sweeps | `more-steps.sbatch` | 1200M / 0:30 | 18 min |
| 60226916 | five sampling seeds, $\sigma = 1.0$ | `resample.sbatch` | 1200M / 0:30 | 23 min |
| 60233034 | localize the break (ambient, eval every 2k) | `localize.sbatch` | 2G / 2:30 | 2 h 00 |
| 60246613 | half lr | `localize.sbatch` | 1800M / 2:30 | 1 h 58 |
| 60256817 | naive control | `localize.sbatch` | 1700M / 2:30 | 1 h 45 |
| 60264427 | batch 4096 | `localize.sbatch` | 1700M / 4:00 | 2 h 23 |
| 60274565, 60291354, 60291357 | $n$ = 100k: ambient, clean, naive Gaussian | `localize.sbatch` | 1600–1800M / 3:00 | 1 h 52 – 2 h 02 |
| 60313028, 60313029 | $n$ = 100k: ambient and naive uniform | `localize.sbatch` | 1600M / 3:00 | 1 h 51 – 2 h 16 |
| 60311981, 60321685 | re-score $n$ = 100k, $\sigma = 1.0$ | `more-steps.sbatch` | 1200M / 0:30 | 3–5 min |
| 60555244–74 | sweep at $n$ = 100k, 28 jobs (`af-n100k-s<σ>-a<arm>`) | `localize.sbatch` | 1900M / 3:00 | 1 h 14 – 1 h 53 |
| 60627029 | re-score all 33 runs at $n$ = 100k | `more-steps.sbatch` | 1200M / 0:50 | 28 min |
| 60632190, 60639921, 60841856, 60846014 | CPU checks | `consolidate-check-cpu.sbatch` | 1500M / 0:20 | – |
| 60636197 | GPU check, consolidation | `consolidate-check.sbatch` | – / 0:30 | 12 min |
| 60641517 | CPU data smoke | `data-smoke-cpu.sbatch` | 6G / 1:00 | 11 min |
| 60639945, 60704833 | GPU data smoke, out of GPU memory | `data-smoke.sbatch` (4 CPUs) | 3G / 1:30 | – |
| 60706992 | GPU memory probe | `mem-probe.sbatch` | 3G / 0:20 | 1 min |
| 60707401 | GPU data smoke | `data-smoke.sbatch` (4 CPUs) | 3G / 1:30 | 1 h 14 |
| 60842135 | GPU check, conditioning | `consolidate-check.sbatch` | – / 0:15 | 6 min |
| 60844562 | raw ImageNet download | `download-imagenet.sbatch` | – | 7 min |
| 60845969 | latent cache download (CPU) | `download-latents.sbatch` | 2G / 1:00 | 3 min |
| 60846098 | cache verification and assembly (CPU) | `verify-latent-cache.sbatch` | 4G / 2:00 | – |
| 60846467 | real-data GPU check | `imagenet-run-check.sbatch` | 3G / 0:10 | 1 min |
| 61368820 | ImageNet B/2 throughput, fp32 b32 / bf16 b32 / bf16 b128, A100 80GB (`--partition=gpu_quad --gres=gpu:a100:1 --cpus-per-task=4`) | `imagenet-speed.sbatch` | 8G / 1:00 | cancelled once the L40S copy reported (human) |
| 61494968 | unknown-σ quick pass: σ estimator, then oracle / plug-in / naive arms, 50k each, 5 sampling seeds (`--partition=gpu_requeue,gpu_quad,gpu --qos=gpuquad_qos --gres=gpu:1 --cpus-per-task=4 --requeue`) | `sigma-quick.sbatch` | 5G / 3:00 | running; plug-in arm failed at launch (argparse in `sigma_est.py`/`train_plugin.py`, fixed with `parse_intermixed_args`), so the job exits 1 after oracle and naive |
| 61495189 | first figure job (afterok:61494968, never satisfiable) | `sigma-figure.sbatch` | 2G / 0:30 | cancelled |
| 61495246 | argparse check of both scripts (`--partition=short`) | `parse-check.sbatch` | 500M / 0:05 | done: both parse correctly |
| 61495249 | plug-in arm rerun: estimator, then noise-robust iMF with σ̂, 50k (same partitions, `--cpus-per-task=2 --requeue`) | `sigma-plugin.sbatch` | 2G / 1:45 | 46 min |
| 61495250 | five-seed rescoring of all three arms + `figures/sigma-quick-samples.png` (afterany:61494968, afterok:61495249) | `sigma-figure.sbatch` | 2G / 0:45 | 15 min, peak 0.77 GB |
| 61499659 | redraw of the figure with readable row labels (`--partition=short`) | `redraw-figure.sbatch` | 1G / 0:10 | done |
| 61500675 | σ-estimator robustness: D ∈ {2, 8, 64}, 1k–50k clean, uniform noise (`--partition=gpu_requeue,gpu_quad,gpu --qos=gpuquad_qos --gres=gpu:1 --cpus-per-task=2`) | `sigma-robust.sbatch` | 2G / 1:30 | 5 min |
| 61500676 | 50% clean: σ estimator, oracle / plug-in / naive, 100k each, W2 + precision/recall, 5 sampling seeds, `figures/sigma-half-samples.png` (same partitions, `--cpus-per-task=4 --requeue`) | `sigma-half.sbatch` | 4G / 5:00 | 2 h 01 min, peak 3.46 GB |
| 61590736 | PR #4 smoke check (`--partition=gpu_requeue,gpu_quad,gpu --gres=gpu:1 --cpus-per-task=2`) | `pr-smoke.sbatch` | 2G / 0:10 | failed: new tests lacked `slug` |
| 61591000 | PR #4 smoke check, rerun | `pr-smoke.sbatch` | 2G / 0:10 | passed: 25 tests, run ids equal main's, estimator both modes, 50 steps with/without `sigma_hat` |
| 61601103, 61601486 | hardening CPU tests (`--partition=short`) | `harden-cpu.sbatch` | 4G / 0:20 | 85 and 93 passed |
| 61601432 | item 1: 2k-step training, 6 cases × trees 1fdefbe / 0c90585 / PR, bitwise (gpu partitions, `--cpus-per-task=4`) | `harden-bitwise.sbatch` | 4G / 1:30 | all identical (PR tree at e86b1fd) |
| 61601853 | items 2–3: labels main vs branch bitwise; 20k fits D = 64 / 8 × both modes (gpu partitions, `--cpus-per-task=2`) | `harden-estimator.sbatch` | 3G / 0:45 | A100: labels identical; D = 64 plain 0.114 (fail), uncertainty 0.094 |
| 61608040 | hardening CPU tests, final head f17aeb7 | `harden-cpu.sbatch` | 4G / 0:20 | 98 passed |
| 61608041 | items 2–3 on f17aeb7 (Quadro RTX 8000) | `harden-estimator.sbatch` | 3G / 0:45 | item 2: main and branch both diverge to NaN identically (log_uniform, uncertainty); item 3 D = 64 RMS 0.1057 / 0.1060 > 0.099: fail; D = 8 pass |
| 61608042 | item 1 on f17aeb7 | `harden-bitwise.sbatch` | 4G / 1:30 | all identical |
| 61611940 | hardening CPU tests, head 2b30325 | `harden-cpu.sbatch` | 4G / 0:20 | passed |
| 61611942 | final 100k-step fits, D = 64 / 8 × both modes (afterok:61611940; gpu partitions, `--cpus-per-task=2`) | `harden-fits.sbatch` | 3G / 1:00 | cancelled (human: superseded by the EMA version) |
| 61612375 | hardening CPU tests, head 6d04e27 (EMA) | `harden-cpu.sbatch` | 4G / 0:20 | 100 passed |
| 61612376 | final fits, 50k steps + EMA, D = 64 / 8 × both modes (afterok:61612375) | `harden-fits.sbatch` | 3G / 1:00 | 7 min 41 s, peak 0.9 GB: D = 64 RMS 0.098 / 0.098 (theory 0.090), D = 8 0.289 / 0.290 (0.289), coverage 0.98 / 0.99 |
| 61613156 | run ids of every config, main 0c90585 vs PR (`--partition=short`) | scratchpad | 1G / 0:05 | all equal |
| 61613295 | CPU tests, PR #6 head 3a4d298 | `harden-cpu.sbatch` | 4G / 0:20 | 101 passed |
| 61613885 | CPU tests, convergence branch 49e1c6d (`--export=ALL,PR=…/pr-conv`) | `harden-cpu.sbatch` | 4G / 0:20 | 105 passed |
| 61614139 | convergence fits D = 64 / 8, defaults (gpu partitions, `--cpus-per-task=2`) | `conv-fits.sbatch` | 2G / 1:30 | 57 s, 0.2 GB: both stop at 11k (converged); D = 64 val 0.0915, noisy 0.1072 (fixed 50k: 0.0984); D = 8 val 0.2738, noisy 0.2944 |
| 61614610 | CPU tests, PR #7 head abe6df4 (patience 20) | `harden-cpu.sbatch` | 4G / 0:20 | 105 passed |
| 61614603 | convergence fits, patience 20 | `conv-fits.sbatch` | 2G / 1:30 | 2 min 17 s, 0.9 GB: D = 64 stop 42k, val 0.0911, noisy 0.1001; D = 8 stop 26k, val 0.2733, noisy 0.2899 |
| 61619116 | end-to-end on main b87adfe: estimate_sigma defaults, oracle + plug-in 5k each (gpu partitions, `--cpus-per-task=2`) | `e2e.sbatch` | 3G / 0:45 | PASS, 8 min 10 s, peak 2.2 GB: estimator stop 42k, noisy RMS 0.1001; run ids distinct; W2 64-D oracle 5.404/5.429/5.444/5.452, plug-in within 0.1% (both near init: EMA 0.9999 at 5k) |
| 61620776 | final-eval setup: ADM ref/sample batches + Inception graph, iMF B/2 `.pth` + FID stats (sha256 in log), TF and JAX envs (`--partition=short --cpus-per-task=2`) | `eval-setup.sbatch` | 4G / 3:00 | downloads done; npz inspection out of memory (npz ignores mmap), envs not built |
| 61621293 | setup retry: npz headers only | `eval-setup.sbatch` | 4G / 1:00 | failed: private numpy header reader missing |
| 61621778 | setup retry 2: public npy header readers, envs | `eval-setup.sbatch` | 4G / 1:00 | 21 min: ADM npz = arr_0 10k images + mu/sigma (+ spatial, CLIP stats); sample batch 50k + labels; iMF stats over 1,281,167 train images; B/2 `.pth` 186 `net.*` tensors; TF 2.15.1, jax 0.4.27 / flax 0.8.5 / diffusers 0.29.2 |
| 61621194 | CPU tests, final-eval branch 9b4a950 (`PR=…/pr-eval`) | `harden-cpu.sbatch` | 4G / 0:20 | 115 passed, 13 skipped (CUDA) |
| 61621298 | PR A bar 4 + check 3 (gpu partitions, `--cpus-per-task=4`) | `robustness.sbatch` | 16G / 2:00 | 1 h 03; all PASS |
| 61621784, 61624927 | PR A bar 2 | `decode-parity.sbatch` | 12G / 0:45 | out of memory: CPU torch decode of 64 at once; then CPU JAX decode (peak 12.07 GB) |
| 61626337 | PR A bar 2, decode in chunks of 4 | `decode-parity.sbatch` | 12G / 0:45 | 4 min 56: max 1 level, 99.994% identical |
| 61621785 | PR A bar 1 | `eval-parity.sbatch` | 32G / 3:00 | failed: numpy 1.23.5 broke scipy 1.17 in adm-tf |
| 61624928 | PR A bar 1 | `eval-parity.sbatch` | 32G / 3:00 | ADM evaluator done (peak 6.8 GB); our step failed (NRFM_OUT unset) |
| 61629088, 61630182 | PR A bar 1, our side vs 61624928's ADM outputs (L40S, then V100 with iMF-primary reference) | `eval-parity.sbatch` | 22G / 3:00 | PASS; 61630182 peak 12.6 GB |
| 61630181, 61632019, 61632013 | CPU tests: PR A b95e212; PR A and nn on main a20e88e | `pr-cpu.sbatch` | 4G / 0:20 | 117; 125; 120 passed |
| 61622946, 61624428 | FMD download (8.4 GB), analysis | `fmd-inspect.sbatch` | 4G / 2:00 | done (first analysis crashed on desktop.ini) |
| 61625561, 61625901 | FMD PR CPU tests (`PR=…/pr-fmd`) | `pr-cpu.sbatch` | 4G / 0:20 | 2 failures (noise-fit bias, missing pin), then 113 passed |
| 61625594/95 | FMD data + smoke on 94bb009 | | | cancelled (noise fit fixed) |
| 61625902 | FMD assemble + residual report (short, 2 CPUs) | `fmd-data.sbatch` | 12G / 1:30 | 3 min, peak 0.53 GB (now 1G) |
| 61625903 | FMD GPU smoke, 300 updates (gpu partitions, `--cpus-per-task=4`) | `fmd-smoke.sbatch` | 12G / 0:45 | 4 min 40, peak 4.8 GB (now 7G) |
| 61622990, 61623394, 61623682, 61624029 | M4Raw analysis and noise follow-ups | `m4raw-inspect*.sbatch` | 4G / 0:30 | done (M4Raw on hold) |
| 61623735 | nn-similarity CPU tests | `harden-cpu.sbatch` | 4G / 0:20 | 112 passed |
| 61623736, 61626338 | nn-similarity GPU check | `nn-check.sbatch` | 24G / 1:30 | hub rejected commit SHA; then checks pass, 50k run out of GPU memory (class-token view) |
| 61629089 | nn-similarity GPU check, b7b9dfa | `nn-check.sbatch` | 24G / 1:30 | 29 min, peak 24.0 GB (next: 36G): checks pass; ADM 50k vs ImageNet val median 0.682, p99 0.946, 0.67% > 0.95 |
| 61632975, 61635743 | corruption PR CPU tests (`PR=…/pr-corrupt`) | `pr-cpu.sbatch` | 4G / 0:20 | 140 passed + pin failure (expected; new ids printed); rerun with updated pins queued |
| 61635742 | corruption PR noise stats per dataset; spiral old main vs PR (short, 4 CPUs) | `corrupt-stats.sbatch` | 8G / 0:45 | 51 s, peak 1.25 GB: all as expected |
| 61633315 | PR B: iMF-B-2.pth key mapping (short) | `imf-keys.sbatch` | 4G / 0:15 | 11 s: 186/186 match; missing only our v-head |
| 61633649 | PR B CPU tests | `pr-cpu.sbatch` | 4G / 0:20 | 134 passed |
| 61633650 | PR B bar 3: official iMF-B/2, FID-50K, 1 step, ω 8, [0.4, 0.65] (gpu partitions, `--cpus-per-task=4`) | `imf-parity.sbatch` | 12G / 2:00 | failed at 47 min: GPU OOM in decoding (floats kept on device) |
| 61637491, 61637492 | PR B CPU tests → bar 3 rerun (0a575cc; Quadro RTX 8000) | `pr-cpu.sbatch`, `imf-parity.sbatch` | 4G; 24G / 2:00 | 136 passed; 51 min, peak 20.2 GB: FID-50K 3.398 (PASS) |
| 61643663 | PR B: IS convention gap on ADM's 50k samples | `is-convention.sbatch` | 16G / 0:30 | 2 min 52: ADM convention 215.84 (= ADM evaluator), iMF convention 226.85 (×1.051) |
| 61664729 | CPU suite on main 0adf283 (#11 + #12) | `pr-cpu.sbatch` | 4G / 0:20 | 146 passed; run ids equal the pins |
| 61665111, 61665763, 61667332 | nn-in-final_eval CPU tests | `pr-cpu.sbatch` | 4G / 0:20 | 2 failures (cache stream opened on a hit; histogram on identical values), then 151, then 152 passed |
| 61665765 | nn-in-final_eval GPU check (gpu partitions, 8 CPUs) | `nn-fe-check.sbatch` | 40G / 8:00 | spiral passed (both references); ImageNet failed: imported run dir predated #11 |
| 61667333 | nn-in-final_eval GPU check B: fresh iMF import (setting hash 40ef0cffdb13 matches: samples reused), DINOv2 cache of 1.28M train images, iMF-B/2 nn | `nn-fe-check.sbatch` | 40G / 8:00 | 6 h 56 min, peak 27.8 GB: cache `imagenet/nn/dinov2-152a1d8814a8.npy` (5.25 GB); FID/IS/P/R identical to #12; nn vs train median 0.708, p99 0.946, 0.68% > 0.95 |
| 61758726 | IS gap: imf-gpu env (JAX/Flax CUDA, their repo at bf60cd7, official Flax checkpoint) (short) | `imf-env.sbatch` | 4G / 1:00 | queued |
| 61758726 | (env job) | | | env built; only its import check failed (no GPU on the CPU node: needs JAX_PLATFORMS=cpu), so 61758737 was dropped |
| 61759685, 61758738 | IS gap, first submissions (L40S, 6 h) | | | cancelled: estimated start Dec 7 |
| 61765003 | IS gap, all four checks in one job | | | cancelled: start estimate Dec 7; split |
| 61770284, 61772273 | IS gap: sampler parity | `is-gap-parity.sbatch` | 16G / 0:30 | failed: repo not on PYTHONPATH; then JAX GPU convolutions with pip cuDNN 9.28 (jaxlib 0.4.30 wants 9.1) |
| 61772446 | imf-gpu env: cuDNN pinned to 9.1.1.17 (short) | `imf-env-cudnn.sbatch` | 2G / 0:20 | done |
| 61772447 | IS gap: sampler parity, iMF side on CPU (V100 for ours) | `is-gap-parity.sbatch` | 16G / 0:30 | PASS: max |Δ| 1.3e-4, rel. L2 2.8e-6; restored official weights (step 800640) |
| 61765005, 61770286 | ω sweep; combined scorer job | | | cancelled: sweep redundant after parity; scorer job split |
| 61772744 | IS gap: iMF's decode + scorer on our 50k on GPU | `is-gap-score.sbatch` | 24G / 2:00 | failed: their JAX GPU cuDNN execution fails on a V100 even with cuDNN 9.1.1.17 |
| 61772745 | IS gap: iMF's just_evaluate end to end | `is-gap-ref.sbatch` | | cancelled: same JAX GPU failure expected |
| 61774459 | IS gap: decode + CPU scorer in one GPU job | | | cancelled: start estimate Dec 6; split |
| 61776371, 61776372 | IS gap: decode; CPU scorer | | 16G | decode out of memory (50k images held twice by torch.cat); scorer never ran |
| 61778497 | IS gap: our PyTorch decode of the 50k, streamed into a memmap (any GPU, 2 CPUs) | `is-gap-decode.sbatch` | 8G / 1:15 | 30 min, peak 2.0 GB: (50000, 3, 256, 256) uint8 |
| 61778498 | IS gap: iMF's jax_fid scorer on CPU (short, 16 CPUs) | `is-gap-score.sbatch` | 32G / 4:00 | failed after 50 min (features done): compute_stats' multihost gather breaks on a CPU backend; peak 23.9 GB |
| 61783590 | IS gap: iMF's scorer (jax_fid, CPU), compute_stats without the gather | `is-gap-score.sbatch` | 32G / 4:00 | 36 min, peak 4.5 GB: on our 50k FID 3.3961, IS 254.40 (published 3.39 / 255.3) |
| 62010168 | W2S raw download (43.7 GB), listing, layout (short) | `w2s-download.sbatch` | 4G / 6:00 | failed at 8.4 GB (curl 92, HTTP/2 stream error); peak 22 MB |
| 62011555 | same, resumed over HTTP/1.1 with a retry loop | `w2s-download.sbatch` | 1G / 6:00 | 54 min, 43.7 GB complete; layout raw/ImageNNN/wf_channel{0,1,2}.npy (400 × 512², uint16); readme: FOVs 1–80 train, 81–120 test |
| 62015614 | W2S diagnostics, 3 channels, FOVs 1–80 read from the zip (short) | `micro-diag.sbatch` | 6G / 6:00 | OOM-killed at 14 min |
| 62016766 | same at 16G | `micro-diag.sbatch` | 16G / 6:00 | 44 min, peak 4.5 GB: w2s.json, w2s-diagnostics.png |
| 62012061 | CIFAR cleanup: run ids (incl. configs/cifar10) and CPU suite at main e104e4e | `pr-cpu.sbatch` | 4G / 0:20 | run ids pinned; suite OOM-killed in the CIFAR-10 tests |
| 62012224 | same on the cleanup branch | `pr-cpu.sbatch` | 4G / 0:20 | OOM-killed at the same test |
| 62012400 | suite at main e104e4e | `pr-cpu.sbatch` | 12G / 0:20 | 180 passed, 13 skipped; peak 4.4 GB |
| 62012402 | suite on the cleanup branch (norm_p 0) | `pr-cpu.sbatch` | 12G / 0:20 | 185 passed, 1 failed: my manifest test (per-process sha256 cache); peak 4.6 GB |
| 62012570 | same after the test fix (41eee18) | `pr-cpu.sbatch` | 7G / 0:20 | 186 passed, 13 skipped; peak 4.0 GB |
| 62012900 | CIFAR-10 data and 10% split into nrfm-data (short) | `cifar-data.sbatch` | 4G / 0:30 | cancelled: server at ~80 KB/s |
| 62013550 | same, resumable curl | `cifar-data.sbatch` | 4G / 2:00 | 25 min, MD5 ok; train/test.npz and clean0.10-seed42.json |
| 62012901 | CIFAR PR (43b4563): run ids and CPU suite | `pr-cpu.sbatch` | 7G / 0:20 | 2 failed (unpinned id; README parser), superseded |
| 62012902 | CIFAR iMF GPU smoke (old spec) | `cifar-imf-smoke.sbatch` | 16G / 0:45 | cancelled before start: spec replaced |
| 62013531 | CIFAR iMF PR (16a3187): CPU suite and run ids | `pr-cpu.sbatch` | 7G / 0:20 | 4 failed (test-side: json import, nongaussian None, unpinned id) |
| 62014643 | CPU suite on 4340950 (fixes) | `pr-cpu.sbatch` | 7G / 0:20 | 172 passed, 14 skipped; peak 0.77 GB |
| 62014644 | full suite on a GPU node, 4340950 | `pr-gpu.sbatch` | 7G / 0:30 | timed out at ~85% (V100S), 2 F seen; peak 1.7 GB |
| 62021893 | same, 1:30, verbose | `pr-gpu.sbatch` | 7G / 1:30 | 31 min, 184 passed, 2 failed: CUDA device mismatches in test_final_eval and test_name_alias (tests from #9 and the rename) |
| 62024504, 62024505 | GPU and CPU suites on b37f921 (those two tests made device-correct) | `pr-gpu`, `pr-cpu.sbatch` | 7G / 1:30, 7G / 0:20 | GPU: 185 passed, 1 failed (test_name_alias: CPU noise, line 58); CPU: 172 passed, 14 skipped |
| 62021913 | GPU suite on main e104e4e | `pr-gpu.sbatch` | 7G / 1:30 | 191 passed, the same 2 failed: both CUDA test failures predate this PR |
| 62027812 | GPU rerun of test_name_alias + test_final_eval on 84a203c | `pr-gpu.sbatch` | 7G / 1:30 | 24 passed (V100S): with 62024504, the whole suite passes on GPU |
| 62030332 | W2S residual-std check (caveat i): channel 1, FOVs 1–10 | `w2s-resid-check.sbatch` | 4G / 0:45 | 1 min, peak 1.5 GB: model holds; photon axis included the dark offset (correction in the diagnostics section) |
| 62021913 | same on main e104e4e: are the GPU failures inherited? | `pr-gpu.sbatch` | 7G / 1:30 | queued |
| 62013532 | bitwise single-GPU parity vs 5c634b0, imf + noise_robust_imf, 300 steps | `parity.sbatch` | 4G / 0:45 | 6 min, peak 1.1 GB: losses and every ckpt tensor (net, ema, opt, sched, rng) bitwise equal for both |
| 62013628 | CIFAR iMF GPU smoke: torchrun 2 × L40S, 32/GPU, 300 steps, steps 1/2/4/8 (after 62013550) | `cifar-imf-smoke.sbatch` | 16G / 0:45 | cancelled pending (est. Dec 8): human wants it ASAP on O2 |
| 62030696, 62030697 | same on 2 × L40S and on 2 × V100S (sbatch --test-only: L40S Dec 7 07:06, V100S 14:40; RTX 8000 12:17; A40/A100 later); the first to start runs, the other is cancelled | `cifar-imf-smoke{,-v100s}.sbatch` | 16G / 0:45 | queued |
| 62030775 | CIFAR iMF 1-GPU smoke, 32/step, 300 steps, any gpu_quad card (numbers now; the 2-GPU check stays queued) | `cifar-imf-smoke-1gpu.sbatch` | 8G / 0:30 | started at once on a V100S; CUDA OOM at 32/GPU (31.7 GiB) |
| 62031491 | same at 16/GPU | `cifar-imf-smoke-1gpu.sbatch` | 8G / 0:30 | V100S: 0.753 s/step at 16 (21 img/s), peak 19.5 GB; eval at 1/2/4/8 steps ran; full run ≈ 336 V100S-hours |
| — | 62030697 (2 × V100S at 32/GPU) cancelled: would OOM like 62030775; 62030696 (2 × L40S, 48 GB) stays queued | | | |
| Modal ap-6NnvMviljKDmPPNEW5KtEM | W2S pilot dry run at 256² (arm A, 1 × H100, 200 steps + evaluation) | `modal_pilot.py --mode dry` | — | passed: 0.23 s/step at 32/GPU; A = 648 tiles × 8; test 3,239 after the filter; baseline DINOv2 nn median 0.907 (IQR 0.884–0.923), 1.0% > 0.95 |
| Modal ap-xW6ta9LB7XQ46nGwwJqTKV | arm A alone on 4 × H100 (human) | `modal_pilot.py --mode A` | — | no GPU container in 12 min; stopped 03:03 |
| Modal ap-g5qvInWsru6V02yMF5As0U | **arm A on 1 × H100: global batch 32 (was 128 on 4 GPUs; human, via lead)**, 20k steps (≈ 990 passes over A's 648 tiles × 8), snapshots 5k/10k/20k, full memorization eval | `modal_pilot.py --mode A1` | — | 85 min, $7.36: samples are patch-grid noise; no memorization because no learning (Blocked on) |
| Modal ap-XZNqKqVz5cSwlERpenzjiS | W2S memorization pilot, arms A and B, 4 × H100 each, 20k steps, snapshots 5k/10k/20k (human-approved, cap $60) | `modal_pilot.py --mode full` | — | no GPU container allocated (still none at 02:34 EST, 3 h after launch; H100:4 capacity or workspace limit; cost $0.004); options sent to the lead, awaiting a decision |
| 62046218 | Hagen 2021 (GigaDB folder 04 = paper's 20× dataset 3) and EMDiffuse: download and layout | `candidates-download.sbatch` | 4G / 4:00 | 20 min, data complete; layout step failed on a .DS_Store |
| 62047409 | candidate diagnostics (Hagen done; EMDiffuse failed on a .DS_Store) | `candidates-diag.sbatch` | 16G / 3:00 | 12 min, peak 7.0 GB |
| 62048707 | candidate diagnostics, EMDiffuse | `candidates-diag.sbatch` | 11G / 3:00 | 5 min, peak 1.3 GB |
| Modal ap-2FBiZIMDOwvu6ipe8rzTOn | 2 × H100 smoke (modal_smoke.py, env Noise-Robust-Flow-Maps; human-approved, cap $10): env `main` refused app_create | 32/GPU, 300 steps | — | ranks bitwise equal, losses finite; 0.202 s/step; peak 35.4 GB (rank 1), 51.8 GB (rank 0 with eval); ≤ ~$1.5 H100 time (billing hour pending) |
| 62011169 | FMD diagnostics, 9 setups, fields 1–18 (short, 4 CPUs) | `micro-diag.sbatch` | 12G / 6:00 | 3 min, peak 1.5 GB |
| 61624090 | torchvision 0.29.1+cu126 into nrfm (short) | `torchvision-install.sbatch` | 2G / 0:15 | done, torch unchanged |
| 61374089 | same on an L40S 48GB (`--gres=gpu:l40s:1` on the command line) | `imagenet-speed.sbatch` | 8G / 1:00 | 16 min, peak 2.8 GB |

Cancelled or failed with no result: 60626861, 60628326, 60636214 (duplicates or oversized);
60712569 (not needed); 60841574 (three test bugs), 60841575, 60842116; 60845032 (obsolete);
60846066 (out of memory, rerun as 60846098).

## Results

**ImageNet throughput (61374089, one L40S 48 GB; main 1fdefbe, iMF-B/2, 50k training latents, 400 steps,
timed over steps 100–400).** fp32, batch 32 (the config): 1.01 s/step, 32 images/s, so 240 epochs ≈ 112
days on one GPU. bf16, batch 32: 0.52 s/step, 62 images/s, ≈ 58 days. bf16, batch 128: out of memory on
48 GB. A full iMF-B/2 run is out of reach on one GPU; it needs multi-GPU training, a shorter budget, or
bf16 (fp32 is the approved precision).

**50% clean (61500676; D = 64, n = 100k, σ² ~ U[0, 1], seed 42, 100k updates).** Estimator: RMS log-σ
error 0.094 on the noisy points, coverage 98.0%. At 100k, mean ± SE over five sampling seeds (one
training seed; SE is sampling spread only), at 1 / 2 / 4 / 8 steps. In-plane precision/recall
(r = 0.05) ignore off-plane error, so read them beside W2 in 64-D and the off-plane RMS:

| arm | W2, 64-D | off-plane RMS | W2, plane | precision | recall |
|---|---|---|---|---|---|
| oracle | 1.211 / 0.636 / 0.454 / 0.430 | 0.151 / 0.077 / 0.053 / 0.051 | 0.247 / 0.190 / 0.174 / 0.160 | 0.27 / 0.29 / 0.37 / 0.45 | 0.84 / 0.88 / 0.92 / 0.96 |
| plug-in | 1.157 / 0.600 / 0.461 / 0.439 | 0.143 / 0.073 / 0.054 / 0.051 | 0.250 / 0.174 / 0.183 / 0.169 | 0.25 / 0.34 / 0.42 / 0.54 | 0.78 / 0.93 / 0.93 / 0.96 |
| naive | 1.584 / 2.104 / 2.700 / 2.982 | 0.195 / 0.265 / 0.340 / 0.376 | 0.398 / 0.275 / 0.340 / 0.378 | 0.25 / 0.24 / 0.25 / 0.24 | 0.66 / 0.87 / 0.92 / 0.91 |

(SE ≤ 0.023 for W2, ≤ 0.011 for precision/recall.) Plug-in minus oracle in 64-D W2, paired by
sampling seed: −0.055 / −0.035 / +0.008 / +0.009 (SE ≈ 0.001), so the arms differ by under 6% either
way and neither is better at every step count. The oracle does not recover the spiral
(`figures/sigma-half-samples.png`): at 4 and 8 steps both ambient arms show the outer arms of the
spiral, but the inner turns are filled in and 1–2-step samples are discs; naive is a diffuse blob.
The 1-step map degrades late (oracle 64-D W2 at 1 step 0.74 at 50k, 1.22 at 100k; plug-in 0.80,
1.16), as in the Blocked-on item. By the brief, the clean-count sweep does not start.

**σ-estimator robustness (61500675; seed 42, σ² ~ U[0, 1], 50% clean, scored on the ~50k noisy points
against their true σ).** RMS error of log σ̂, coverage of σ < σ̂·e^{2s}, and the brief's prediction
1/√(2(D − 2)):

| setting | RMS log-σ error | coverage | predicted |
|---|---|---|---|
| D = 2, 50k clean | 1.149 | 0.921 | (ill-posed) |
| D = 8, 50k clean | 0.296 | 0.967 | 0.289 |
| D = 64, 50k clean | 0.093 | 0.973 | 0.090 |
| D = 64, 25k / 5k / 1k clean | 0.094 / 0.093 / 0.093 | 0.975 / 0.975 / 0.975 | 0.090 |
| D = 64, uniform noise, 50k clean | 0.063 | 0.997 | — |

The error follows the codimension prediction at D = 8 and 64 and is flat across σ bins there (D = 64:
0.116 for σ ≤ 0.25, 0.089–0.093 above); at D = 2 it grows with σ (0.84 to 1.28) and coverage falls
to 0.89 at σ > 0.75. The clean-set size does not matter from 1k to 50k. Uniform noise is estimated
better than Gaussian (lighter tails make ‖n‖² less variable: about 0.090·√(0.8/2) ≈ 0.057 expected)
and the Gaussian-trained uncertainty over-covers it.

**Unknown σ quick pass (D = 64, n = 100k, 25% clean, σ² ~ U[0, 1], seed 42, 50k updates).** Estimator
(61495249): RMS error of log σ̂ 0.153 on held-out clean points with fresh noise (σ log-uniform in
[0.01, 2]) and 0.093 on the noisy training points against their true σ; σ < σ̂·e^{2s} for 97.7% and
97.2% (calibrated: 97.7% expected). W2 in 64-D at 50k, mean ± SE over five sampling seeds
(61495250; one training seed, so the SE is sampling spread only):

| arm | 1 step | 2 steps | 4 steps | 8 steps |
|---|---|---|---|---|
| oracle, true σ | 0.761 ± 0.004 | 0.549 ± 0.003 | 0.514 ± 0.003 | 0.503 ± 0.004 |
| plug-in, σ̂ | 0.794 ± 0.004 | 0.563 ± 0.003 | 0.518 ± 0.003 | 0.503 ± 0.004 |
| naive | 2.509 ± 0.006 | 3.408 ± 0.009 | 4.328 ± 0.009 | 4.899 ± 0.009 |

Plug-in minus oracle at 2 steps, paired by sampling seed: +0.014 ± 0.001 (every seed positive); it
closes 99.6% of the naive–oracle gap there. The plug-in arm tracks the oracle at every evaluation
(10k–50k). But no arm learns the spiral: oracle and plug-in give a filled disc with a faint rim at
8 steps, naive a diffuse blob (`figures/sigma-quick-samples.png`), so this compares failures of
the same kind. Training-seed variance and the kill criterion need seeds 43–44.

All numbers are seed 42 only: signals, not results. $W_2^{64\text{D}}$ at $k = 1\,/\,2\,/\,8$ steps.

**Sweep at $n = 100{,}000$**, 75% clean (60555244–74 and the $\sigma = 1.0$ runs; all 33 re-scored
on one node by 60627029). Clean iMF: 1.166 / 0.639 / 0.374.

| $\sigma$ | iMF, Gaussian | noise-robust iMF, Gaussian | noise-robust iMF, uniform | iMF, uniform |
|---|---|---|---|---|
| 0.05 | 1.130 / 0.639 / 0.391 | 1.206 / 0.690 / 0.382 | 1.161 / 0.657 / 0.378 | 1.123 / 0.631 / 0.390 |
| 0.1 | 0.999 / 0.572 / 0.417 | 1.087 / 0.605 / 0.387 | 1.074 / 0.595 / 0.391 | 1.085 / 0.658 / 0.414 |
| 0.2 | 1.282 / 0.782 / 0.459 | 1.079 / 0.603 / 0.385 | 1.021 / 0.579 / 0.396 | 1.037 / 0.593 / 0.461 |
| 0.25 | 1.095 / 0.632 / 0.489 | 1.041 / 0.613 / 0.387 | 1.012 / 0.621 / 0.397 | 1.040 / 0.592 / 0.488 |
| 0.33 | 0.997 / 0.585 / 0.555 | 0.986 / 0.572 / 0.388 | 0.977 / 0.565 / 0.390 | 1.086 / 0.597 / 0.559 |
| 0.5 | 0.919 / 0.643 / 0.880 | 1.009 / 0.551 / 0.378 | 1.017 / 0.541 / 0.383 | 0.912 / 0.676 / 0.927 |
| 0.75 | 1.124 / 1.314 / 1.990 | 1.030 / 0.558 / 0.395 | 1.053 / 0.540 / 0.392 | 1.275 / 1.416 / 1.862 |
| 1.0 | 1.841 / 2.508 / 3.657 | 1.146 / 0.661 / 0.406 | 1.102 / 0.601 / 0.405 | 2.339 / 2.879 / 3.650 |

- **8 steps.** Noise-robust iMF is within 0.035 of clean iMF at every $\sigma$ for both noise types;
  standard iMF degrades from $\sigma = 0.1$ (Gaussian 0.417 at 0.1, 0.880 at 0.5, 3.657 at 1.0).
  In the plane, ambient stays at 0.10–0.15; standard iMF rises from 0.11 to 0.46–0.50.
- **2 steps.** The two are within 0.07 up to $\sigma = 0.33$ (except Gaussian 0.2) and part from
  $\sigma = 0.5$.
- **1 step.** Neither is consistently better below $\sigma = 0.75$ (differences up to 0.2 either
  way); all values sit near clean iMF's weak 1.17.
- Uniform noise, off-model for the ambient target, behaves like Gaussian.
- At $\sigma = 1.0$ noise-robust iMF improves with more steps while standard iMF gets worse as it
  learns the noisy data. Across five sampling seeds (60226916) $\sigma = 1.0$ runs vary by up to
  0.15 at 2 and 8 steps.

**In-plane $W_2$ at $\sigma = 1.0$, $n = 100{,}000$** (60321685), $k = 1 / 2 / 4 / 8$: clean
0.234 / 0.160 / 0.125 / 0.107; ambient Gaussian 0.246 / 0.185 / 0.169 / 0.131; ambient uniform
0.250 / 0.179 / 0.154 / 0.138; standard Gaussian 0.390 / 0.296 / 0.443 / 0.495; standard uniform
0.387 / 0.311 / 0.417 / 0.461.

**Sweeps at $n = 10{,}000$** (60187230–88, 60207440–43; re-scored 60204483, 60224909). Noise-robust iMF
is below standard iMF at 2 and 8 steps from $\sigma = 0.2$ on, as at $n = 100{,}000$. But from
$\sigma = 0.5$ no arm recovers the spiral: ambient Gaussian is 0.865 / 0.929 at 2 / 8 steps at
$\sigma = 0.5$ and gets worse with more steps at $\sigma = 1.0$ (1.332 / 2.030). Ten times the
points closes that gap to clean iMF.

**One-step break at $n = 10{,}000$.** Ambient Gaussian at $\sigma = 1.0$ scored 5.507 at 1 step at
100k after 0.94–1.29 from 30k to 90k. The retrain with
evaluation every 2k steps (60233034) reproduces it exactly. It is a progressive drift of the
one-step map from 92k to 100k (1.65 → 5.84), with 96% of samples more than 2 from the plane. Each
of three changes removes it (1-step $W_2^{64\text{D}}$):

| run | lowest, step | 80k | 100k | 2-step, 100k |
|---|---|---|---|---|
| $n$ = 10k, batch 1024, lr $10^{-4}$ (60233034) | 0.91, 32k | 1.20 | 5.51 | 1.33 |
| half lr (60246613) | 0.75, 50k | 1.06 | 1.30 | 1.49 |
| batch 4096 (60264427) | 1.30, 24k | 1.54 | 1.60 | 2.02 |
| $n$ = 100k (60274565) | 0.79, 40k | 1.13 | 1.15 | 0.66 |

A slower rise of the 1-step off-plane error is not ambient-specific: clean iMF has it too
(per-coordinate RMS 0.093 at 40k → 0.144 at 100k) while its in-plane $W_2$ improves.

**Clean iMF by $D$** (60027106, 60038059): in-plane $W_2$ at 1 step is 0.724 / 0.519 / 0.389 /
0.293 / 0.236 at $D$ = 2 / 8 / 16 / 32 / 64, and 0.100 at 8 steps for $D = 64$. Hence $D = 64$.

## Next step

Merged: #20 (CIFAR on iMF only) and #21 (package layout: `src/nrfm`, `scripts/eval`, `scripts/tools`).
Real data is Hagen 20x actin at 512² (human, 2026-12-07); W2S dropped. **Hagen pilot: fails the fixed criterion; a
model problem** (ap-JO4e0uzmQ4ELXcJyModEiA, 66f3b56; Modal total $19.58 of $20 with the crashed launch and the check).
Samples of both arms are patch-grid noise: each 32 × 32 token independently actin-like texture or background, no
structure across tokens; 8 steps saturate (`figures/hagen-pilot/nearest-hagen-pilot2-A-step20000-*.png`). The
training tiles are clean cells (`training-tiles-hagen-pilot2-A.png`). In-training FID (500 samples, vs test) at
5k/10k/15k/20k, 1 step: A 464/485/433/423, B 457/486/432/423; 8 steps: A 608/603/477/537, B 591/565/450/526: B no
better than A. (ii) A's median DINOv2 nn similarity to training tiles 0.23/0.19/0.17 (1 step, 5k/10k/20k) and
0.24/0.30/0.33 (8 steps), below the test baseline's IQR [0.861, 0.904] (median 0.885; 0.05% above 0.95), because the
samples are not images. B's own evaluation timed out on Modal (20 min); rerun on O2 at 20k (62098852). The same
failure as the W2S arm A (u-prediction, patch 16), so x-prediction did not fix it. The loss by t is not the cause
(tbins above).
Real-data assemble 62075188 (10.2 GB peak): split identical to the prep (80/20, 16 groups), GAT a = 3.98, b = −403,
lo/hi 1.38/9.61, cuts clean −0.730 / noisy −0.735.
**Patch-grid diagnosis (brief 2026-12-07, top priority; Modal cap $10, human).** T1 (token_mixing.py, Modal CPU,
e18b289): attention is gated off in every model we trained. attn_scale RMS mean/max: official ImageNet iMF-B/2
0.123/0.585, Hagen B 20k EMA 0.009/0.015, MNIST (2000 steps) 0.001/0.001; other tokens' response to one perturbed
patch at t = 1: 13%, 0.13%, 0.001% of the patch's own. LayerScale gates start at 0 (as official) and Adam at lr 1e-4
opens them slowly; h and class reach patch tokens only through attention, so the Hagen output is the same at t = 1
and 0.5. Patch dim is not the discriminator. No porting bug. T2 (patch 16 and 8 on 2 x 2-averaged 256, 8 tiles,
3k steps) launched 12:55. Human: no four-arm launch; report the winning patch with a cost estimate and stop.
**T2 and the LayerScale check (Modal, 2026-12-07; `figures/patch-ladder/`): no setting overfits 8 tiles in 3k steps.**
2 x 2-averaged 256, 8 tiles, batch 8, lr 1e-4, x-pred. Nearest-tile MSE at 1 step (flat-image baseline 0.219), EMA /
online: patch 16 0.311 / 0.163, patch 16 + layerscale_init 0.1 0.310 / 0.166, patch 8 0.313 / 0.129; attn_scale
(online) 0.011, 0.108, 0.011. EMA (0.9999) keeps 74% of the init at 3k steps: flat grey. Online samples learn the
intensity histogram but stay independent patch blocks, also with the gates opened. Step time (batch 8): patch 16
0.144 s, patch 8 0.225 s. Diagnostics spend $2.68 of $10. No setting can be recommended yet.
**T3 (Modal, online weights, 8 samples, 3k steps, batch 8, lr 1e-4): the positive control fails too.** Nearest-sample
MSE vs flat baseline: MNIST x-pred 0.313 (1 step) vs 0.308, MNIST u-pred 0.310 vs 0.308, Hagen patch 16 plain flow
matching (layerscale 0.1, 50-step Euler) 0.165 vs 0.219. All samples are independent per-patch blocks, MNIST
included (`figures/patch-ladder/overfit-{mnist-x,mnist-u,hagen-fm-p16}.png`). The 3k-step protocol cannot separate a
Hagen bug from under-training: at this lr and length this DiT has not learned cross-token structure for any data.
Diagnostics spend $5.44 of $10.
**GMM interim (6 of 15 runs, 100k steps, 06188ba):** map_mse@1 plain 0.270/0.270/0.264 vs adaptive 0.0220/0.0222/
0.0219 (seeds 42-44): adaptive about 12x lower; u_mse plain 0.388/0.384/0.383 vs adaptive 0.398/0.395/0.408. Not a
verdict until all arms are in. Summary dry run on 8 of 15 (62134009, gmm_summary.py works): map_mse@1 plain
0.268 +- 0.002, adaptive 0.022 +- 0.0001, IV 0.266 +- 0.004 (n=2); u_mse 0.385 +- 0.002, 0.400 +- 0.004, 0.351 +- 0.0005.
**Proposed fourth arm (needs the human's budget):** exact inverse variance (PR #22's form) on the GMM, branch
claude/gmm-exact-iv 7407ece (loss-weighting + the PR's objective, hook and tests), seeds 42-44, 100k steps, one L4
each: about $5.7, plus about $0.5 for its suites on Modal.
**x-prediction PR branch (claude/x-prediction f5420c4):** `model.layerscale_init` moved into `nrfm.models.build`
(gates filled after construction), since editing the vendored imfDiT.py broke its upstream hash pin (suite 62100549:
1 failed, 195 passed). CPU suite 62120391: 196 passed. **PR #23 open**
(https://github.com/eddykang06/noise-robust-flowmaps/pull/23); GPU suite 62072290 and parity 62072291 queued on O2.
**MNIST positive control at 5k steps (main's config, batch 64; `figures/mnist-timescale/digits-net-5000.png`):** still
patch-grid noise. Online FID 824 (1 step) / 602 (2 steps), class accuracy 16-17% (chance 10%), attn_scale 0.021;
EMA FID 1602, accuracy 10%. Our pipeline has no verified from-scratch pixel success; the timescale is beyond 5k steps.
The run hit its 50-min cap at 14:59 (about 7k steps, one point). Diagnostics spend $9.37 of $10. GMM relaunched 15:00.
**Inverse-variance PR #22** (https://github.com/eddykang06/noise-robust-flowmaps/pull/22, claude/inverse-variance
ea6a846 off main 2971f40): objective.weighting: inverse_variance only; Modal suites CPU 180 passed / 15 skipped, L4
195 passed. **MNIST timescale** (configs/mnist.yaml as on main, Modal H100, 14:09): 0.415 s/step at batch 64 (fp32,
JVP, guidance), so the 50-min cap reaches about 7k steps; GMM paused again 14:08 for the GPU.
**GMM paused (human, 2026-12-07 13:21):** app ap-iQnog2G3OVMrzPwMoiDlmp stopped so the H100 diagnostics get GPUs
(the workspace runs about 4-5 GPUs at once). Partial runs resume bitwise from their checkpoints: plain s42 and s43 at
60k, plain s44 and adaptive s42 at 40k; 11 runs not started. Relaunch all 15 calls after the diagnostics. Caveat on arm 3
(inverse_variance at 06188ba): its running mean includes the current batch before the weights are computed, so an
example's own residual enters its weight with coefficient 0.01 / bin count (not exactly minimiser-preserving); the
exact, past-batch form goes to main as its own PR (claude/inverse-variance). A rerun is the human's call.
**GMM loss weighting launched 2026-12-07 12:08 EST** (Modal ap-iQnog2G3OVMrzPwMoiDlmp, `modal_gmm.py` 8cf99c7, tree
claude/loss-weighting 06188ba; 5 arms x seeds 42-44, 100k steps, evaluations every 20k, one L4 each; bound $33.8 of
$35). The L4 timing pilot caught two PR bugs, both fixed with tests: `torch.bincount` has no deterministic CUDA kernel
(a08da14: one-hot matmul), and the training loop bypassed `exact_scores` (286357b: one `scores()` for loop and
`evaluate`). GMM tests on the L4: 8 passed (CUDA included). 0.06 s/step. Only 2 of 15 containers started at first.
PR suites: claude/loss-weighting CPU green (62075489, 182 passed; gmm run id pinned, 29a46af). claude/x-prediction
CPU green (62076792, 193 passed, 66f3b56). Its synthetic split fixture had chained all fields into one overlap group:
blobs cut by the border give zero-shift edge peaks ≥ OVERLAP between unrelated fields (62076530). Fixed in the
fixture (interior blobs); the module stays: on real data that artifact can only over-merge, and the split equals the
prep's. GPU suite 62072290 and parity 62072291 pending.
O2 smoke 62030696 cancelled (human, 2026-12-07).

## Blocked on

**Known gap (lead, 2026-12-07):** `final_eval`'s `nn_references` reads `observed.x`, which the lazy Hagen
`Tiles` set refuses; it fails loudly on Hagen. Fine for the pilot (its own evaluation crops tiles); must work before
the real four-arm runs.

**Hagen 20x actin prep (62073223, hagen_prep.py; `figures/candidates/hagen-{prep.json,filter.png}`):** 16 overlap groups (53 fields, one of 14), kept whole in one split: 80 train / 20 test (test 4, 9, 13, 15, 22, 26, 27, 32, 33, 44, 46, 55, 65, 68, 79, 80, 81, 89, 91, 94); arm A = fields 5, 7, 21, 35, 57, 64, 72, 82. Low-exposure noise a = 3.98, b = −403 (counts). Foreground filter, 512² tiles at stride 64 (50,000 per 80 fields), kept: f = 10% train clean 41,423, arm A 4,127, noisy 37,872, test 10,713; f = 25% 31,122 / 3,283 / 23,445 / 7,882; f = 50% 15,140 / 1,871 / 6,508 / 3,352. By eye 25% keeps tiles with one or two cells and drops fragments; 50% drops whole cells. Noisy tiles pass less often (the smoothed noisy background is wider). Input scaling (mean/std map, to be replaced by the 0.5–99.5% → [−1, 1] map): clean p99.9 5.1, max 25; ≥ 1% of noisy pixels sit at the GAT floor (dim background with a z + b ≤ 0).

**Hagen noisy-filter calibration and GAT floor (62074471, hagen_calib.py; `figures/candidates/hagen-calib.json`):** the noisy threshold set to give the clean foreground-pixel share (32.9%) on the paired train fields makes noisy and clean keep/drop agree for 96–98% of tiles at f = 10–50% for every smoothing k = 3–9 (best k = 9: 98.4 / 96.5 / 94.6%); kept at f = 25%: 31,122 clean vs 31,040 noisy (was 23,445). Adopted in the module (5cf56f7). GAT floor: 2.7% of pixels in kept noisy tiles (median tile 2.8%, p99 4.7%; 3.8% of all noisy pixels) sit below the offset where the GAT clips at 0; proposed fix before the four-arm runs: continue the GAT linearly below a small positive argument (continuous, monotone, about unit noise variance near zero counts), tested on simulated near-zero counts.

**W2S pilot arm A did not learn the data (2026-12-07; Modal ap-g5qvInWsru6V02yMF5As0U, 1 × H100, batch 32, 20k steps, 0.248 s/step, $7.36; pilot total $8.13).** Samples are blocky 16 × 16-px colour noise (the patch-16 token grid), not cells (`figures/w2s-pilot/nearest-A-step20000-{1,8}step.png`). DINOv2 nn similarity to training tiles 0.33–0.52 at every snapshot, far below the test baseline (median 0.907, IQR 0.884–0.923); none > 0.95; FID vs test 215 → 352 (1 step) and 313 → 419 (8 steps) from 5k to 20k; 8-step energy distance diverges (19 → 875). So memorization is untested, not refuted: the model never fit the distribution. A second likely cause (62072170, `figures/w2s-pilot/scaling.json`): the per-channel z-score left the input far from unit scale (background −0.5 to −0.9, p99 3.6–8.6, max 12.7–22.0; up to 61% of pixels near the bottom). Likely cause: velocity prediction on 768-dim pixel patches (16 × 16 × 3), which pixel-space work (Pixel MeanFlow, JiT) replaces by x-prediction; also 640k samples only. Next step needs the human: x-prediction (a model change) or a smaller patch, or Hagen 20x instead.

**Late one-step break of noise-robust iMF at $\sigma = 1.0$, $n = 10{,}000$.** Half the lr, 4× the
batch or 10× the training points each remove it. Keeping the original data and step size would
need gradient clipping or a decaying lr in `build_optimizer` (`src/training.py`), a departure from
the official iMF optimizer; a larger training set needs no code change.

**One-step quality of exact iMF on the toy.** Even clean iMF is far from clean data at 1 step at
every $D$ tried. Options, each a departure from exact iMF: $x$-prediction as in Pixel MeanFlow; a
larger network or more steps; giving the network $t$.

## Dead ends

- MeanFlow with adaptive weighting ($p = 1$) on the checkerboard degrades with training (59157265).
- Exact iMF on the 2-D spiral: in-plane $W_2 \approx 0.72$ at 1 step for every lr and EMA tried (59281303); the network cannot read $t$.
- Giving the network $t$ fixes the 2-D toy ($W_2$ 0.113 at 1 step, 59285877) but is not exact iMF (ruled out 2026-11-11).
- $D = 512$: nothing learned in the plane at 50k steps (59987798), as Pixel MeanFlow reports for $u$-prediction.
- 33% clean with $\sigma^2 \sim \mathcal{U}[0,1]$ per noisy point: no arm learns the spiral, samples are a blob (60098738).
- Batch 256 of DiT-B on one GPU for MNIST or ImageNet: out of memory (60639945, 60704833); configs use batch 64 and 32.
