"""Data diagnostics of two W2S replacements (lead, 2026-12-07): Hagen et al. 2021 (GigaDB 100888; folder 04 = the
paper's 20x widefield dataset 3: BPAE actin and mitochondria, 100 high/low-SNR pairs per stain, 2048^2) and EMDiffuse
(Zenodo 8136295; mouse brain SEM, 9 acquisitions per region). Criteria, in the human's order:
1 data: distinct fields, spatial overlap (pairwise phase-correlation peaks), whether Hagen's two stains image the same
  fields, non-overlapping 256^2 crops at 5/10/25% clean, test split;
2 coherent crops: figure of 16 random 256^2 crops and one full field with a 256 box, fixed intensity scale;
3 clean vs noisy: each noisy image registered to its clean one (sub-pixel phase correlation) and rescaled
  (noisy ~ alpha clean + beta); SNR = std of the smoothed clean signal / noise std, for clean and noisy;
4 noise: Poisson-Gaussian fit var(noisy - prediction) = a pred + b; after the generalized Anscombe transform the
  residual GAT(noisy) - GAT(prediction): std, skew, excess kurtosis, normality test, on bright and dim pixels; lag-1
  correlation; one sigma per image (CV of the residual std over 8 x 8 blocks).
Noise std of a single image (no pair): 1.4826 MAD of horizontal neighbour differences / sqrt 2.
    python candidates_diag.py <candidates_dir> <out_dir> [hagen] [emdiffuse]   # default: both; one json each"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage, stats

CROP, CLEAN_FRACS, RNG = 256, (0.05, 0.10, 0.25), np.random.default_rng(0)


def pages(path, idx=None):
    im = Image.open(path)
    for i in range(im.n_frames) if idx is None else idx:
        im.seek(i)
        yield np.asarray(im, np.float32)


def noise_std(x):
    d = np.diff(x, axis=1)
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def shift(a, b):
    """Sub-pixel (dy, dx) taking b onto a, by phase correlation with a parabolic peak."""
    f = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    c = np.real(np.fft.ifft2(f / (np.abs(f) + 1e-12)))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for d, n, (p, q) in [(i, c.shape[0], (c[i - 1, j], c[(i + 1) % c.shape[0], j])),
                         (j, c.shape[1], (c[i, j - 1], c[i, (j + 1) % c.shape[1]]))]:
        den = p - 2 * c[i, j] + q
        s = d + (0.5 * (p - q) / den if den else 0.0)
        out.append(s - n if s > n / 2 else s)
    return np.array(out), float(c[i, j])


def gat(z, a, b):
    return 2 / a * np.sqrt(np.maximum(a * z + 3 * a * a / 8 + b, 0))


def pair(noisy, clean):
    """Registration, rescale, noise fit and post-GAT residual statistics of one noisy/clean pair."""
    sm = lambda x: ndimage.uniform_filter(x, 5)
    sh, _ = shift(sm(noisy), sm(clean))
    aligned = np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(clean), sh)))
    m = 32   # ignore borders touched by the shift
    n, c = noisy[m:-m, m:-m], aligned[m:-m, m:-m]
    alpha, beta = np.polyfit(sm(c).ravel(), sm(n).ravel(), 1)
    pred = alpha * c + beta
    r = n - pred
    edges = np.quantile(pred, np.linspace(0, 1, 33))
    k = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, 31)
    cnt = np.bincount(k.ravel(), minlength=32)
    ok = cnt > 0   # repeated quantiles (discrete data) leave empty bins
    mean = (np.bincount(k.ravel(), pred.ravel(), 32)[ok] / cnt[ok])
    var = (np.bincount(k.ravel(), r.ravel() ** 2, 32)[ok] / cnt[ok])
    a, b = np.polyfit(mean, var, 1)
    out = {"shift_px": [round(float(v), 3) for v in sh], "alpha": float(alpha), "beta": float(beta), "a": float(a),
           "b": float(b), "fit_r2": float(np.corrcoef(mean, var)[0, 1] ** 2),
           "snr_clean": float(sm(c).std() / noise_std(c)), "snr_noisy": float(sm(n).std() / r.std()),
           "lag1_h": float(np.corrcoef(r[:, :-1].ravel(), r[:, 1:].ravel())[0, 1]),
           "lag1_v": float(np.corrcoef(r[:-1].ravel(), r[1:].ravel())[0, 1])}
    if a > 0:
        g = gat(n, a, b) - gat(pred, a, b)
        bright = pred > np.median(pred)
        for name, sel in (("bright", bright), ("dim", ~bright)):
            v = g[sel]
            out[f"gat_{name}"] = {"std": float(v.std()), "skew": float(stats.skew(v)), "exkurt": float(stats.kurtosis(v)),
                                  "normaltest_p": float(stats.normaltest(RNG.choice(v, 5000, replace=False))[1])}
        blocks = g[: g.shape[0] // 8 * 8, : g.shape[1] // 8 * 8]
        bs = blocks.reshape(8, blocks.shape[0] // 8, 8, blocks.shape[1] // 8).std(axis=(1, 3))
        out["block_std_cv"] = float(bs.std() / bs.mean())
    return out


def summary(rows):
    """Median and range over pairs of every scalar (and of nested GAT stats)."""
    flat = []
    for r in rows:
        f = {}
        for k, v in r.items():
            if isinstance(v, dict):
                f.update({f"{k}.{kk}": vv for kk, vv in v.items()})
            elif isinstance(v, list):
                f[f"{k}_abs"] = float(np.hypot(*v))
            else:
                f[k] = v
        flat.append(f)
    keys = sorted(set().union(*flat))
    return {k: {"median": round(float(np.median([f[k] for f in flat if k in f])), 4),
                "range": [round(float(np.min([f[k] for f in flat if k in f])), 4),
                          round(float(np.max([f[k] for f in flat if k in f])), 4)]} for k in keys}


def overlap(images, factor=4):
    """Largest pairwise phase-correlation peak between distinct images (downsampled), and pairs above 0.1."""
    small = [ndimage.zoom(x, 1 / factor, order=1) for x in images]
    peaks = [(i, j, shift(small[i], small[j])[1]) for i in range(len(small)) for j in range(i + 1, len(small))]
    top = max(peaks, key=lambda t: t[2])
    return {"pairs": len(peaks), "max_peak": round(top[2], 4), "max_pair": top[:2],
            "pairs_above_0.1": sum(p > 0.1 for *_, p in peaks), "median_peak": round(float(np.median([p for *_, p in peaks])), 4)}


def crops_figure(fields, path, title, lo, hi, colour=None):
    """16 random 256^2 crops and one full field with a 256 box, fixed range [lo, hi] (per channel if colour)."""
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(4, 8)
    show = lambda x: (np.clip((x - lo) / (hi - lo), 0, 1) @ colour if colour is not None
                      else np.clip((x - lo) / (hi - lo), 0, 1))
    for k in range(16):
        f = fields[RNG.integers(len(fields))]
        h, w = f.shape[:2]
        i, j = RNG.integers(0, h - CROP), RNG.integers(0, w - CROP)
        ax = fig.add_subplot(gs[k // 4, k % 4])
        ax.imshow(show(f[i:i + CROP, j:j + CROP]), cmap=None if colour is not None else "gray", vmin=0, vmax=1)
        ax.axis("off")
    ax = fig.add_subplot(gs[:, 4:])
    ax.imshow(show(fields[0]), cmap=None if colour is not None else "gray", vmin=0, vmax=1)
    ax.add_patch(Rectangle((fields[0].shape[1] / 2 - CROP / 2, fields[0].shape[0] / 2 - CROP / 2), CROP, CROP,
                           fill=False, ec="yellow", lw=1.5))
    ax.set_title("one full field; yellow box: 256 x 256", fontsize=9)
    ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pairs_figure(pairs, path, title):
    """Example clean | noisy crops; noisy shown on the clean range mapped through alpha, beta (same scale)."""
    fig, axes = plt.subplots(2, len(pairs), figsize=(3 * len(pairs), 6.2))
    for col, (clean, noisy, alpha, beta, lo, hi) in enumerate(pairs):
        axes[0, col].imshow(np.clip((clean - lo) / (hi - lo), 0, 1), cmap="gray", vmin=0, vmax=1)
        axes[1, col].imshow(np.clip((noisy - (alpha * lo + beta)) / (alpha * (hi - lo)), 0, 1), cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, col]:
            ax.axis("off")
    axes[0, 0].set_title("clean", fontsize=9, loc="left")
    axes[1, 0].set_title("noisy, same scale (via alpha, beta)", fontsize=9, loc="left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def crop_counts(n_fields, crops_per_field, test_fields):
    train = n_fields - test_fields
    return {"fields": n_fields, "test_fields": test_fields, "test_crops": test_fields * crops_per_field,
            "crops_per_field": crops_per_field,
            **{f"clean_{int(100 * f)}pct": {"fields": round(f * train), "crops": round(f * train) * crops_per_field}
               for f in CLEAN_FRACS}}


def hagen(d, out):
    files = {(s, q): d / f"{s}-20x-noise1-{q}snr.tif" for s in ("actin", "mito") for q in ("high", "low")}
    clean = {s: list(pages(files[(s, "high")])) for s in ("actin", "mito")}
    rows = {s: [pair(n, c) for n, c in zip(pages(files[(s, "low")]), clean[s])] for s in ("actin", "mito")}
    sm = lambda x: np.log1p(ndimage.uniform_filter(x, 9))
    same = [np.corrcoef(sm(a).ravel(), sm(m).ravel())[0, 1] for a, m in zip(clean["actin"], clean["mito"])]
    other = [np.corrcoef(sm(clean["actin"][i]).ravel(), sm(clean["mito"][(i + 1) % 100]).ravel())[0, 1] for i in range(100)]
    lo = {s: np.percentile(np.stack(clean[s][:20]), 0.5) for s in clean}
    hi = {s: np.percentile(np.stack(clean[s][:20]), 99.5) for s in clean}
    two = [np.stack([(clean["mito"][i] - lo["mito"]) / (hi["mito"] - lo["mito"]),
                     (clean["actin"][i] - lo["actin"]) / (hi["actin"] - lo["actin"])], -1) for i in range(100)]
    colour = np.array([[1, 0, 1], [0, 1, 0]])   # mito magenta, actin green
    crops_figure(two, out / "hagen-crops.png", "Hagen 2021, 20x widefield (paper dataset 3, GigaDB 04): mito magenta, "
                 "actin green, fixed range per stain (0.5-99.5% of 20 clean fields)", 0, 1, colour)
    ex = []
    for i in (0, 37, 74):
        r = rows["actin"][i]
        n = next(pages(files[("actin", "low")], [i]))
        y, x = 900, 900
        ex.append((clean["actin"][i][y:y + CROP, x:x + CROP], n[y:y + CROP, x:x + CROP], r["alpha"], r["beta"],
                   lo["actin"], hi["actin"]))
    pairs_figure(ex, out / "hagen-pairs.png", "Hagen 2021, actin: clean (high SNR) vs noisy (low SNR), 256 x 256 crops")
    return {"stains": {s: summary(v) for s, v in rows.items()}, "same_field_check": {
                "corr_actin_mito_same_index_median": round(float(np.median(same)), 3),
                "corr_actin_mito_other_index_median": round(float(np.median(other)), 3)},
            "overlap_actin_clean": overlap(clean["actin"]),
            "crops": crop_counts(100, (2048 // CROP) ** 2, 20)}


def emdiffuse(d, out):
    root = d / "extracted" / "EMDiffuse_dataset"
    regions = {split: sorted((p for p in (root / split).iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
               for split in ("brain_train", "brain_test")}
    read = lambda p: np.asarray(Image.open(p), np.float32)
    names = sorted(p.name for p in regions["brain_train"][0].glob("*.tif"))
    probe = {n: [noise_std(read(r / n)) / max(read(r / n).std(), 1e-6) for r in regions["brain_train"][:10] if (r / n).exists()]
             for n in names}
    clean_name = min(probe, key=lambda n: np.median(probe[n]))   # the least noisy acquisition
    shape = read(regions["brain_train"][0] / clean_name).shape
    rows, ex, fields = {n: [] for n in names if n != clean_name}, [], []
    for r in regions["brain_train"]:
        if not (r / clean_name).exists():
            continue
        c = read(r / clean_name)
        fields.append(c)
        for n in rows:
            if (r / n).exists() and len(rows[n]) < 20:
                rows[n].append(pair(read(r / n), c))
    lo, hi = np.percentile(np.stack(fields[:10]), [0.5, 99.5])
    crops_figure(fields, out / "emdiffuse-crops.png", f"EMDiffuse brain SEM ({clean_name}, the least noisy "
                 "acquisition), fixed range (0.5-99.5% of 10 regions)", lo, hi)
    shortest = names[0] if names[0] != clean_name else names[1]
    for r in regions["brain_train"][:3]:
        p = pair(read(r / shortest), read(r / clean_name))
        y, x = shape[0] // 2, shape[1] // 2
        ex.append((read(r / clean_name)[y:y + CROP, x:x + CROP], read(r / shortest)[y:y + CROP, x:x + CROP],
                   p["alpha"], p["beta"], lo, hi))
    pairs_figure(ex, out / "emdiffuse-pairs.png", f"EMDiffuse brain: clean ({clean_name}) vs noisy ({shortest}), "
                 "256 x 256 crops, without registration")
    return {"image_shape": list(shape), "files_per_region": names, "clean_file": clean_name,
            "relative_noise_by_file": {n: round(float(np.median(v)), 4) for n, v in probe.items()},
            "regions": {k: len(v) for k, v in regions.items()},
            "pairs_by_noisy_file": {n: summary(v) for n, v in rows.items() if v},
            "overlap_clean": overlap(fields[:40]),
            "crops": crop_counts(len(regions["brain_train"]) + len(regions["brain_test"]),
                                 (shape[0] // CROP) * (shape[1] // CROP), len(regions["brain_test"]))}


if __name__ == "__main__":
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or ("hagen", "emdiffuse"):
        report = {"hagen": hagen, "emdiffuse": emdiffuse}[name](d / name, out)
        print(json.dumps(report, indent=1), flush=True)
        (out / f"{name}.json").write_text(json.dumps(report, indent=1))
