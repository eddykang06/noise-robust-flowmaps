"""FMD vs W2S data diagnostics (brief, 2026-12-06): one protocol per FMD setup or W2S wavelength, on
training fields only (FMD fields 1-18, never 19; W2S fields 1-80, never 81-120: its readme's split).
    python micro_diag.py fmd <out_dir>
    python micro_diag.py w2s <out_dir> <W2S_raw.zip>
Writes <out_dir>/<dataset>.json and <dataset>-{meanvar,qq,bleach}.png. Intensities on the [0, 1] scale of
each dataset's raw code range. Points 7 (noise levels) and 8 (scale) come from the datasets' documentation.
Point 2: pixels excluded from the (a, b) fit for any frame at 0 (excluded_low) or at the top code
(excluded_high); fit_lowzero refits on pixels with <5% zero frames and none saturated (lead review).
Point 9 (one sigma per image): the spread of the residual std over 4 x 4 image regions and over photon bins.
Point 10 (calibration): (a, b) fitted on the first 3 fields applied to the rest, and the residual std and excess
kurtosis under (a, b) scaled by 0.8-1.2, on up to SENSITIVITY_FIELDS fields."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BINS = 64
PHOTON_BINS = [(0, 1), (1, 5), (5, 20), (20, np.inf)]
SENSITIVITY_FIELDS = 6
SCALES = [(0.8, 1), (0.9, 1), (1.1, 1), (1.2, 1), (1, 0.8), (1, 1.2)]
W2S_FIELDS = range(1, 81)   # raw/readme.txt: FOVs 001-080 train, 081-120 test


def binned(m, v, ok):
    """Per intensity bin: mean of m, mean of v, pixel count, over unclipped pixels."""
    idx = np.minimum((m / max(m.max(), 1e-12) * BINS).astype(int), BINS - 1)[ok]
    n = np.bincount(idx, minlength=BINS)
    return (np.bincount(idx, m[ok], BINS), np.bincount(idx, v[ok], BINS), n)


def fit(sm, sv, n):
    """Weighted least squares v = a m + b over bins with pixels; R^2 of the binned fit."""
    k = n > 0
    m, v, w = sm[k] / n[k], sv[k] / n[k], n[k]
    a, b = np.polyfit(m, v, 1, w=np.sqrt(w))
    resid = v - (a * m + b)
    r2 = 1 - np.sum(w * resid ** 2) / np.sum(w * (v - np.average(v, weights=w)) ** 2)
    return float(a), float(b), float(r2), (m, v)


def gat(z, a, b):
    return 2 / a * np.sqrt(np.maximum(a * z + 3 * a * a / 8 + b, 0))


def shift(x, y):
    """Sub-pixel shift between two images by phase correlation (parabolic peak)."""
    f = np.fft.fft2(x - x.mean()) * np.conj(np.fft.fft2(y - y.mean()))
    c = np.real(np.fft.ifft2(f / (np.abs(f) + 1e-12)))
    i, j = np.unravel_index(np.argmax(c), c.shape)
    sub = []
    for d, axis_len, (p, q) in [(i, c.shape[0], (c[i - 1, j], c[(i + 1) % c.shape[0], j])),
                                 (j, c.shape[1], (c[i, j - 1], c[i, (j + 1) % c.shape[1]]))]:
        off = 0.5 * (p - q) / (p - 2 * c[i, j] + q) if (p - 2 * c[i, j] + q) != 0 else 0.0
        s = d + off
        sub.append(s - axis_len if s > axis_len / 2 else s)
    return float(np.hypot(*sub))


def field_stats(z, top):
    """Points 1, 2, 5, 6 for one field: z [N, H, W] on [0, 1]; `top` the maximum code on that scale."""
    m, v = z.mean(0), z.var(0, ddof=1)
    low, high = z.min(0) <= 0, z.max(0) >= top
    clipped = low | high
    sparse_zeros = ((z <= 0).mean(0) < 0.05) & ~high
    trace = z.mean((1, 2))
    n = len(z)
    t = np.arange(n)
    detrended = trace - np.polyval(np.polyfit(t, trace, 1), t)
    e = z - m
    pairs = np.linspace(0, n - 2, min(20, n - 1)).astype(int)
    consec = np.mean([np.corrcoef(e[k].ravel(), e[k + 1].ravel())[0, 1] for k in pairs])
    block = max(n // 10, 1)
    bright = m > np.median(m)
    return {
        "bins": binned(m, v, ~clipped), "unclipped": float(1 - clipped.mean()),
        "excluded_low": float(low.mean()), "excluded_high": float(high.mean()),
        "bins_lowzero": binned(m, v, sparse_zeros), "used_lowzero": float(sparse_zeros.mean()),
        "at_max": float((z >= top).mean()), "at_zero": float((z <= 0).mean()),
        "bleach_ratio": float(trace[-block:].mean() / trace[:block].mean()), "trace": trace / trace[:block].mean(),
        "fluct_ratio": float(detrended.std() / np.sqrt(v.mean() / m.size)),
        "consec_corr": float(consec),
        "drift_px": shift(z[:block].mean(0), z[-block:].mean(0)),
        "avg_rel_noise": float(np.median(np.sqrt(v[bright] / n) / m[bright])),
        "frame_snr": float(np.median(m[bright] / np.sqrt(v[bright]))),
        "bleach_bias": float(np.max(np.abs(np.convolve(trace, np.ones(block) / block, "valid") / trace.mean() - 1))),
    }


def residuals(z, a, b, frames):
    """GAT residuals: frame k minus the mean of the other transformed frames, scaled for that mean's noise
    (unit variance if the transform stabilizes); with each pixel's photon count m / a."""
    f = gat(z, a, b)
    n = len(f)
    total = f.sum(0)
    r = np.stack([(f[k] - (total - f[k]) / (n - 1)) / np.sqrt(1 + 1 / (n - 1)) for k in frames])
    return r, z.mean(0) / a


def shape(rs):
    r = np.concatenate([x.ravel() for x in rs])
    return float(r.std()), float(stats.skew(r)), float(stats.kurtosis(r))


def diagnose(fields, top, frames):
    """`fields(k)` yields the first k fields (all if None), each z [N, H, W] on [0, 1]; the per-group summary."""
    per = [field_stats(z, top) for z in fields(None)]
    pooled = [sum(p["bins"][i] for p in per) for i in range(3)]
    a, b, r2, curve = fit(*pooled)
    per_field = [fit(*p["bins"])[:2] for p in per]
    a5, b5, r25 = fit(*[sum(p["bins_lowzero"][i] for p in per) for i in range(3)])[:3]
    rs, photons = [], []
    for z in fields(None):
        r, ph = residuals(z, a, b, frames)
        rs.append(r)
        photons.append(np.broadcast_to(ph, r.shape))
    r, ph = np.concatenate([x.ravel() for x in rs]), np.concatenate([x.ravel() for x in photons])
    sample = np.random.default_rng(0).choice(r, 5000, replace=False)
    spatial = {f"{d}{lag}": float(np.mean([np.corrcoef(x[..., :-lag].ravel() if d == "h" else x[:, :-lag].ravel(),
                                                            x[..., lag:].ravel() if d == "h" else x[:, lag:].ravel())[0, 1]
                                             for x in rs])) for d in "hv" for lag in (1, 2)}
    by_photons = {f"{lo}-{hi}": dict(share=float(np.mean((ph >= lo) & (ph < hi))),
                                     std=float(r[(ph >= lo) & (ph < hi)].std()) if np.any((ph >= lo) & (ph < hi)) else None)
                  for lo, hi in PHOTON_BINS}
    regions = [x.reshape(len(x), 4, x.shape[1] // 4, 4, x.shape[2] // 4).std(axis=(0, 2, 4)).ravel() for x in rs]
    region_cv = float(np.median([g.std() / g.mean() for g in regions]))
    stds = [v["std"] for v in by_photons.values() if v["std"] is not None and v["share"] > 0.01]
    first3 = [sum(p["bins"][i] for p in per[:3]) for i in range(3)]
    a3, b3 = fit(*first3)[:2]
    transfer = shape([residuals(z, a3, b3, frames)[0] for k, z in enumerate(fields(None)) if k >= 3])
    sens = {f"a*{fa} b*{fb}": shape([residuals(z, a * fa, b * fb, frames)[0] for z in fields(SENSITIVITY_FIELDS)])
            for fa, fb in SCALES}
    base = shape(rs[:SENSITIVITY_FIELDS])
    q = np.linspace(0.005, 0.995, 199)
    return {
        "fields": len(per), "a": a, "b": b, "r2": r2,
        "a_cv": float(np.std([x[0] for x in per_field]) / np.mean([x[0] for x in per_field])),
        "b_range": [float(min(x[1] for x in per_field)), float(max(x[1] for x in per_field))],
        "unclipped": float(np.mean([p["unclipped"] for p in per])),
        "excluded_low": float(np.mean([p["excluded_low"] for p in per])),
        "excluded_high": float(np.mean([p["excluded_high"] for p in per])),
        "fit_lowzero_a_b_r2": [a5, b5, r25], "used_lowzero": float(np.mean([p["used_lowzero"] for p in per])),
        "at_max": float(np.mean([p["at_max"] for p in per])), "at_zero": float(np.mean([p["at_zero"] for p in per])),
        "photons_median": float(np.median(ph)),
        "resid_std": float(r.std()), "resid_skew": float(stats.skew(r)), "resid_exkurt": float(stats.kurtosis(r)),
        "normaltest_5000": [float(x) for x in stats.normaltest(sample)], "resid_std_by_photons": by_photons,
        "spatial_corr": spatial,
        "region_std_cv": region_cv, "photon_bin_std_ratio": float(max(stds) / min(stds)) if stds else None,
        "fit3_a_b": [a3, b3], "fit3_on_rest_std_skew_exkurt": transfer,
        "sensitivity_base_std_skew_exkurt": base, "sensitivity": sens,
        **{k: float(np.median([p[k] for p in per])) for k in
           ("bleach_ratio", "fluct_ratio", "consec_corr", "drift_px", "avg_rel_noise", "frame_snr", "bleach_bias")},
        "_curve": [c.tolist() for c in curve], "_qq": [stats.norm.ppf(q).tolist(), np.quantile(r, q).tolist()],
        "_trace": np.mean([p["trace"] for p in per], 0).tolist(),
    }


def fmd(out):
    from src.datasets import fmd as ds
    groups = {}
    for setup in ds.IDS:
        raw, _, meta = ds.load(setup)
        idx = [meta["fields"].index(f) for f in ds.TRAIN]

        def fields(k, raw=raw, idx=idx):
            for i in idx[:k]:
                yield np.asarray(raw[i], np.float32) / 255
        groups[setup] = diagnose(fields, 1.0, [0, 12, 24, 36, 49])
        print(setup, {k: v for k, v in groups[setup].items() if not k.startswith("_")}, flush=True)
    return groups


def w2s(out, archive):
    """Per wavelength channel, the 400 widefield frames of each training FOV (uint16, read from the zip)."""
    import zipfile
    zf = zipfile.ZipFile(archive)
    groups = {}
    for ch in range(3):
        def fields(k, ch=ch):
            for f in list(W2S_FIELDS)[:k]:
                with zf.open(f"raw/Image{f:03d}/wf_channel{ch}.npy") as fh:
                    yield np.load(fh).astype(np.float32) / 65535
        groups[f"channel{ch}"] = diagnose(fields, 1.0, [0, 100, 200, 300, 399])
        print(ch, {k: v for k, v in groups[f"channel{ch}"].items() if not k.startswith("_")}, flush=True)
    return groups


def figures(groups, name, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for g, s in groups.items():
        m, v = s["_curve"]
        line, = axes[0].plot(m, v, ".", ms=3, label=g)
        xs = np.linspace(0, max(m), 50)
        axes[0].plot(xs, s["a"] * xs + s["b"], "-", lw=0.8, color=line.get_color())
        axes[1].plot(*s["_qq"], lw=1, label=g)
        axes[2].plot(s["_trace"], lw=1, label=g)
    axes[0].set(xlabel="temporal mean", ylabel="temporal variance", title=f"{name}: mean-variance, Poisson-Gaussian fit")
    lim = [-4.5, 4.5]
    axes[1].plot(lim, lim, "k--", lw=0.7)
    axes[1].set(xlabel="normal quantile", ylabel="residual quantile", xlim=lim, ylim=lim, title="QQ after GAT")
    axes[2].set(xlabel="frame", ylabel="mean intensity / first 10%", title="bleaching")
    for ax in axes:
        ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"{name}-diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    name, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    groups = fmd(out) if name == "fmd" else w2s(out, Path(sys.argv[3]))
    (out / f"{name}.json").write_text(json.dumps({g: {k: v for k, v in s.items() if not k.startswith("_")}
                                                  for g, s in groups.items()}, indent=1))
    figures(groups, name, out)
