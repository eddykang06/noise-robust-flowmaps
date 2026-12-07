"""Is Hagen 20x actin's residual lag-1 correlation (0.33, candidates_diag.py) correlated noise or a rescale artefact?
(lead, 2026-12-07). Per field (100):
(1) background = pixels where the clean (high-exposure) image is below its mode + 2 robust sigma (sigma = 1.4826 x the
    median deviation below the mode), eroded by 15 px; lag-1 (horizontal, vertical) and lag-2 autocorrelation of the
    low-exposure frame's mean-subtracted values there, over pixel pairs with both pixels in the region;
(2) the same on the high-exposure frame (camera reference);
(3) the residual noisy - (alpha clean + beta), alpha and beta fitted on bright pixels only (clean above its 90th
    percentile, 5 x 5 smoothed), lag-1 on all pixels, on the background and on bright pixels;
(4) noise power spectrum of 128 x 128 background patches (fully inside the region), averaged over fields: the power on
    the kx = 0 and ky = 0 lines (row / column patterns) relative to the rest.
    python hagen_lag.py <hagen_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

PATCH = 128


def pages(path):
    im = Image.open(path)
    for i in range(im.n_frames):
        im.seek(i)
        yield np.asarray(im, np.float32)


def background(clean):
    hist = np.bincount(clean.astype(np.int64).ravel())
    mode = float(hist.argmax())
    below = clean[clean < mode]
    sigma = 1.4826 * float(np.median(mode - below))
    return ndimage.binary_erosion(clean < mode + 2 * sigma, iterations=15)


def lag_corr(x, mask, dy, dx):
    """Correlation of x with itself shifted by (dy, dx), over pairs with both pixels in mask."""
    h, w = x.shape
    a, b = x[:h - dy, :w - dx], x[dy:, dx:]
    m = mask[:h - dy, :w - dx] & mask[dy:, dx:]
    u, v = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum()))


def lags(x, mask):
    return {"h1": lag_corr(x, mask, 0, 1), "v1": lag_corr(x, mask, 1, 0), "h2": lag_corr(x, mask, 0, 2),
            "v2": lag_corr(x, mask, 2, 0)}


def patch_power(x, mask):
    """|FFT|^2 of the mean-subtracted 128 x 128 patches fully inside mask (non-overlapping grid)."""
    out = []
    for i in range(0, x.shape[0] - PATCH + 1, PATCH):
        for j in range(0, x.shape[1] - PATCH + 1, PATCH):
            if mask[i:i + PATCH, j:j + PATCH].all():
                p = x[i:i + PATCH, j:j + PATCH]
                out.append(np.abs(np.fft.fft2(p - p.mean())) ** 2)
    return out


def main(d, out):
    d, out = Path(d), Path(out)
    rows, nps = {"low_background": [], "high_background": [], "residual_all": [], "residual_background": [],
                 "residual_bright": []}, []
    sm = lambda x: ndimage.uniform_filter(x, 5)
    fractions = []
    for low, high in zip(pages(d / "actin-20x-noise1-lowsnr.tif"), pages(d / "actin-20x-noise1-highsnr.tif")):
        mask = background(high)
        fractions.append(float(mask.mean()))
        rows["low_background"].append(lags(low, mask))
        rows["high_background"].append(lags(high, mask))
        bright = high > np.percentile(high, 90)
        alpha, beta = np.polyfit(sm(high)[bright], sm(low)[bright], 1)
        r = low - (alpha * high + beta)
        full = np.ones_like(mask)
        rows["residual_all"].append(lags(r, full))
        rows["residual_background"].append(lags(r, mask))
        rows["residual_bright"].append(lags(r, bright))
        nps += patch_power(low, mask)
    report = {"background_fraction": {"median": round(float(np.median(fractions)), 3),
                                      "range": [round(min(fractions), 3), round(max(fractions), 3)]}}
    for name, rs in rows.items():
        report[name] = {k: {"median": round(float(np.median([r[k] for r in rs])), 4),
                            "range": [round(float(np.min([r[k] for r in rs])), 4), round(float(np.max([r[k] for r in rs])), 4)]}
                        for k in rs[0]}
    p = np.mean(nps, 0)
    p[0, 0] = np.nan   # the mean, removed
    rest = np.nanmean(np.where((np.arange(PATCH)[:, None] != 0) & (np.arange(PATCH)[None] != 0), p, np.nan))
    report["nps"] = {"patches": len(nps), "kx0_line_over_rest": round(float(np.nanmean(p[1:, 0]) / rest), 3),
                     "ky0_line_over_rest": round(float(np.nanmean(p[0, 1:]) / rest), 3),
                     "high_over_low_frequency": round(float(np.nanmean(p[PATCH // 4:3 * PATCH // 4, PATCH // 4:3 * PATCH // 4])
                                                            / np.nanmean(p[1:PATCH // 8, 1:PATCH // 8])), 3)}
    print(json.dumps(report, indent=1))
    (out / "hagen-lag.json").write_text(json.dumps(report, indent=1))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    im = axes[0].imshow(np.log10(np.fft.fftshift(p)), cmap="viridis")
    fig.colorbar(im, ax=axes[0])
    axes[0].set(title=f"log10 noise power, low-exposure background\n({len(nps)} patches of {PATCH}², centred spectrum)")
    f = np.fft.fftfreq(PATCH)[1:PATCH // 2]
    axes[1].plot(f, np.nanmean(p[1:PATCH // 2, 1:], 1), label="along ky (mean over kx ≠ 0)")
    axes[1].plot(f, np.nanmean(p[1:, 1:PATCH // 2], 0), label="along kx (mean over ky ≠ 0)")
    axes[1].set(xlabel="frequency (cycles / px)", ylabel="power", title="radial structure", yscale="log")
    axes[1].legend(fontsize=8, frameon=False)
    axes[2].plot(f, p[1:PATCH // 2, 0], label="kx = 0 line (row-constant patterns)")
    axes[2].plot(f, p[0, 1:PATCH // 2], label="ky = 0 line (column-constant patterns)")
    axes[2].axhline(rest, color="gray", ls="--", lw=1, label="mean off the axes")
    axes[2].set(xlabel="frequency (cycles / px)", ylabel="power", title="axis lines vs the rest", yscale="log")
    axes[2].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "hagen-nps.png", dpi=120)


if __name__ == "__main__":
    main(*sys.argv[1:3])
