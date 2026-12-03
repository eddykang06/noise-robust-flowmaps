"""FMD residual-Gaussianity report (brief: report, don't gate): per cached setup, raw frames of the
training fields minus their field's avg50, after the transform and scaled to the raw noise level
(r = (normalize(raw) - normalize(avg50)) * scale, expected variance 49/50 since avg50 contains the
frame): variance overall and by avg50 intensity tercile, adjacent-pixel correlation (horizontal,
vertical), skewness, excess kurtosis. Usage: python fmd_residuals.py (from the PR tree, NRFM_DATA set)."""
import numpy as np

from src.datasets import fmd

print(f"{'setup':18s} {'a':>8s} {'b':>9s} {'var':>6s} {'var by tercile (dark/mid/bright)':>34s} {'corr h':>7s} {'corr v':>7s} {'skew':>6s} {'kurt':>6s}")
for setup in fmd.IDS:
    raw, gt, meta = fmd.load(setup)
    train = [meta["fields"].index(f) for f in fmd.TRAIN]
    r, level = [], []
    for i in train[::3]:  # every third training field: enough pixels, bounded memory
        clean = fmd.normalize(np.asarray(gt[i]), meta).numpy()[0, 0]
        noisy = fmd.normalize(np.asarray(raw[i, ::5]), meta).numpy()[:, 0]   # 10 of the 50 frames
        r.append((noisy - clean) * meta["scale"])
        level.append(np.broadcast_to(np.asarray(gt[i]), noisy.shape))
    r, level = np.concatenate(r), np.concatenate(level)
    edges = np.quantile(level, [1 / 3, 2 / 3])
    bins = [r[level <= edges[0]], r[(level > edges[0]) & (level <= edges[1])], r[level > edges[1]]]
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    flat = r.ravel()
    z = (flat - flat.mean()) / flat.std()
    print(f"{setup:18s} {meta['a']:8.4f} {meta['b']:9.2e} {flat.var():6.3f} "
          f"{' / '.join(f'{b.var():.3f}' for b in bins):>34s} {corr(r[..., :-1], r[..., 1:]):7.3f} "
          f"{corr(r[:, :-1], r[:, 1:]):7.3f} {float((z ** 3).mean()):6.2f} {float((z ** 4).mean() - 3):6.2f}")
