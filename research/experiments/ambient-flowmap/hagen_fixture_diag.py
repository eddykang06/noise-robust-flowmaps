"""Why test_hagen's synthetic fields all join one overlap group: pairwise phase-correlation peaks (hagen.peak) on the
fixture's 4x-downsampled clean fields, the shift of each peak, and the same with the pages as assemble reads them.
    python hagen_fixture_diag.py <tree>"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path[:0] = [f"{sys.argv[1]}/src", sys.argv[1], f"{sys.argv[1]}/tests"]
from nrfm.datasets import hagen
from test_hagen import BLOBS, SIZE

rng = np.random.default_rng(0)
fields, big = [], None
for k in range(20):
    s = np.zeros((SIZE + 16, SIZE + 16))
    for _ in range(BLOBS):
        i, j = rng.integers(0, SIZE + 16, 2)
        yy, xx = np.ogrid[:SIZE + 16, :SIZE + 16]
        s += 3000 * np.exp(-((yy - i) ** 2 + (xx - j) ** 2) / (2 * rng.uniform(6, 14) ** 2))
    big = s if k == 0 else big
    fields.append(big[8:8 + SIZE, 16:16 + SIZE] if k == 1 else s[8:8 + SIZE, 8:8 + SIZE])
high = np.clip(100 + np.stack(fields) + rng.normal(0, 5, (20, SIZE, SIZE)), 0, 65535).astype(np.uint16)
small = [ndimage.zoom(x.astype(np.float32), 0.25, order=1) for x in high]
print("thumb", small[0].shape, "mean/std", small[0].mean(), small[0].std())
for i, j in [(0, 1), (0, 2), (2, 3), (4, 9), (5, 17)]:
    a, b = small[i], small[j]
    f = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    c = np.real(np.fft.ifft2(f / (np.abs(f) + 1e-12)))
    print((i, j), "peak", round(hagen.peak(a, b), 4), "at", np.unravel_index(c.argmax(), c.shape),
          "surface sd", round(c.std(), 4), "c[0,0]", round(c[0, 0], 4))
p = np.array([[hagen.peak(small[i], small[j]) for j in range(20)] for i in range(20)])
print("off-diagonal peaks (excl. 0-1): quantiles", np.quantile(p[np.triu_indices(20, 1)][1:], [0, 0.5, 0.9, 1]).round(4))
