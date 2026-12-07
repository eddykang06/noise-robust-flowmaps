"""Do Hagen 20x actin's long and short exposures share one clean distribution? (lead, 2026-12-07). Per field (100),
the short exposure registered to the long one (sub-pixel phase correlation), each with its offset (histogram mode)
removed, and both averaged over 8 x 8 bins so that noise is small:
(1) saturation: % of pixels at 65535 and at the stack's own maximum, long and short;
(2) relation: short against long by decile of long; linear fit short ~ alpha long + beta; residual as % of the
    decile's signal; a quadratic term (bending: saturation or nonlinearity) vs the intercept (constant shift);
(3) distribution: quantiles (1-99.9%) of the binned long values vs those of the binned short values mapped by the
    least-squares line through their quantiles; max difference as % of the long's dynamic range (0.1-99.9%),
    over all quantiles and over the top 10%;
(4) % of non-overlapping 256 x 256 tiles that contain a pixel at the stack maximum.
    python hagen_exposure.py <hagen_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from candidates_diag import shift

Q = np.r_[np.linspace(0.01, 0.99, 99), 0.995, 0.999]


def pages(path):
    im = Image.open(path)
    for i in range(im.n_frames):
        im.seek(i)
        yield np.asarray(im, np.float32)


def offset(x):
    return float(np.bincount(x.astype(np.int64).ravel()).argmax())


def bin8(x):
    h, w = (x.shape[0] // 8) * 8, (x.shape[1] // 8) * 8
    return x[:h, :w].reshape(h // 8, 8, w // 8, 8).mean((1, 3))


def main(d, out):
    d, out = Path(d), Path(out)
    long_path, short_path = d / "actin-20x-noise1-highsnr.tif", d / "actin-20x-noise1-lowsnr.tif"
    top = {"long": max(float(x.max()) for x in pages(long_path)), "short": max(float(x.max()) for x in pages(short_path))}
    sat, deciles, fits, tiles, L, S = {"long": [], "short": []}, [], [], [], [], []
    for lo, sh in zip(pages(long_path), pages(short_path)):
        for name, x in (("long", lo), ("short", sh)):
            sat[name].append((100 * float((x >= 65535).mean()), 100 * float((x >= top[name]).mean())))
        tiles.append(100 * float(np.mean([(lo[i:i + 256, j:j + 256] >= top["long"]).any()
                                          for i in range(0, 2048, 256) for j in range(0, 2048, 256)])))
        s, _ = shift(ndimage.uniform_filter(lo, 5), ndimage.uniform_filter(sh, 5))
        sh = np.real(np.fft.ifft2(ndimage.fourier_shift(np.fft.fft2(sh), s)))
        bl, bs = bin8(lo - offset(lo))[4:-4, 4:-4], bin8(sh - offset(sh))[4:-4, 4:-4]   # borders: shift wrap-around
        alpha, beta = np.polyfit(bl.ravel(), bs.ravel(), 1)
        quad = np.polyfit(bl.ravel(), bs.ravel(), 2)
        edges = np.quantile(bl, np.linspace(0, 1, 11))
        k = np.clip(np.searchsorted(edges, bl, side="right") - 1, 0, 9)
        dec = []
        for i in range(10):
            m = k == i
            ml, ms = bl[m].mean(), bs[m].mean()
            dec.append(100 * (ms - (alpha * ml + beta)) / max(abs(alpha * ml + beta), 1e-9))
        deciles.append(dec)
        span = bl.max()
        fits.append({"alpha": float(alpha), "beta_pct_of_range": 100 * float(beta / (alpha * span)),
                     "quad_bend_pct_at_max": 100 * float(quad[0] * span ** 2 / (alpha * span))})
        L.append(bl.ravel())
        S.append(bs.ravel())
    L, S = np.concatenate(L), np.concatenate(S)
    ql, qs = np.quantile(L, Q), np.quantile(S, Q)
    a, b = np.polyfit(qs, ql, 1)
    diff = np.abs(ql - (a * qs + b))
    dyn = np.quantile(L, 0.999) - np.quantile(L, 0.001)
    med = lambda v: round(float(np.median(v)), 4)
    rng = lambda v: [round(float(np.min(v)), 4), round(float(np.max(v)), 4)]
    report = {
        "camera_max_seen": top,
        "saturation_pct": {n: {"at_65535": {"median": med([v[0] for v in r]), "range": rng([v[0] for v in r])},
                               "at_stack_max": {"median": med([v[1] for v in r]), "range": rng([v[1] for v in r])}}
                           for n, r in sat.items()},
        "tiles_256_with_stack_max_pct": {"median": med(tiles), "range": rng(tiles), "mean": round(float(np.mean(tiles)), 3)},
        "relation": {"alpha": {"median": med([f["alpha"] for f in fits]), "range": rng([f["alpha"] for f in fits])},
                     "intercept_pct_of_range": {"median": med([f["beta_pct_of_range"] for f in fits]),
                                                "range": rng([f["beta_pct_of_range"] for f in fits])},
                     "quadratic_bend_pct_at_max": {"median": med([f["quad_bend_pct_at_max"] for f in fits]),
                                                   "range": rng([f["quad_bend_pct_at_max"] for f in fits])},
                     "residual_pct_by_decile_median": [med(np.array(deciles)[:, i]) for i in range(10)],
                     "residual_pct_by_decile_iqr": [[round(float(np.quantile(np.array(deciles)[:, i], q)), 2)
                                                     for q in (0.25, 0.75)] for i in range(10)]},
        "distribution": {"rescale_a_b": [round(float(a), 4), round(float(b), 3)],
                         "max_quantile_diff_pct_of_range": round(100 * float(diff.max() / dyn), 3),
                         "max_quantile_diff_top10_pct_of_range": round(100 * float(diff[Q >= 0.9].max() / dyn), 3),
                         "quantile_diff_pct_by_q": {f"{q:.3f}": round(100 * float(v / dyn), 3)
                                                    for q, v in zip(Q[::10].tolist() + Q[-3:].tolist(),
                                                                    diff[::10].tolist() + diff[-3:].tolist())}}}
    print(json.dumps(report, indent=1))
    (out / "hagen-exposure.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
