"""FMD dataset analysis: layout, file counts, PIL modes and ranges, saturation, whether avgS and gt
are (circular) averages of the raw frames, and per-FOV Poisson-Gaussian (a, b) on the [0, 1] scale
from the temporal mean and variance of the 50 raw frames (pixels never at 0 or 255).
Usage: python fmd_inspect.py <fmd root>."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
TABLE1 = {"Confocal_BPAE_B": (1.39e-2, -2.16e-4), "Confocal_BPAE_G": (1.37e-2, -1.85e-4), "Confocal_BPAE_R": (1.21e-2, -1.54e-4),
          "Confocal_FISH": (9.43e-2, -1.60e-3), "Confocal_MICE": (1.94e-2, -2.68e-4), "TwoPhoton_BPAE_B": (3.31e-2, -8.39e-4),
          "TwoPhoton_BPAE_G": (2.55e-2, -5.43e-4), "TwoPhoton_BPAE_R": (2.10e-2, -4.57e-4), "TwoPhoton_MICE": (3.38e-2, -9.16e-4),
          "WideField_BPAE_B": (2.29e-4, 2.35e-4), "WideField_BPAE_G": (1.94e-3, 1.91e-4), "WideField_BPAE_R": (3.55e-4, 1.95e-4)}
load = lambda f: np.asarray(Image.open(f))
for cfg in sorted(p for p in root.iterdir() if p.is_dir()):
    levels = sorted(d.name for d in cfg.iterdir() if d.is_dir())
    print(f"== {cfg.name}: levels {levels}")
    if cfg.name == "test_mix":
        for lv in levels:
            files = sorted((cfg / lv).glob("*.png"))
            print(f"  {lv}: {len(files)} files, e.g. {[f.name for f in files[:3]]}")
        continue
    fovs = sorted((p for p in (cfg / "raw").iterdir() if p.is_dir()), key=lambda p: int(p.name))
    counts = {lv: Counter(len(list((cfg / lv / f.name).glob("*.png"))) for f in fovs) for lv in levels}
    first = sorted((cfg / "raw" / fovs[0].name).glob("*.png"))
    img = Image.open(first[0])
    print(f"  {len(fovs)} FOVs {[f.name for f in fovs][:3]}..; files per FOV {counts}; mode {img.mode} size {img.size}; names {first[0].name}..{first[-1].name}")
    rows = []
    for fov in fovs:
        raw = np.stack([load(f) for f in sorted((cfg / "raw" / fov.name).glob("*.png"))]).astype(np.float64)
        if raw.ndim == 4:
            raw = raw[..., 0]
        gt = load(cfg / "gt" / fov.name / "avg50.png").astype(np.float64)
        gt = gt[..., 0] if gt.ndim == 3 else gt
        avg2 = load(sorted((cfg / "avg2" / fov.name).glob("*.png"))[0]).astype(np.float64)
        avg2 = avg2[..., 0] if avg2.ndim == 3 else avg2
        circ = (raw[0] + raw[1]) / 2
        mean, var = raw.mean(0), raw.var(0, ddof=1)
        ok = (raw.min(0) > 0) & (raw.max(0) < 255)
        a, b = np.polyfit(mean[ok] / 255, var[ok] / 255**2, 1)
        rows.append((fov.name, a, b, (raw == 255).mean(), (gt == 255).mean(), np.abs(gt - mean).max(),
                     np.abs(avg2 - circ).max(), mean.mean() / 255, ok.mean()))
    r = np.array([x[1:] for x in rows])
    t = TABLE1.get(cfg.name)
    print(f"  a per FOV {r[:,0].min():.3g}..{r[:,0].max():.3g} (median {np.median(r[:,0]):.3g}; Table 1 {t[0]:.3g}); "
          f"b {r[:,1].min():.2g}..{r[:,1].max():.2g} (median {np.median(r[:,1]):.2g}; Table 1 {t[1]:.2g})")
    print(f"  raw at 255: {r[:,2].mean():.2%} (max FOV {r[:,2].max():.2%}); gt at 255 {r[:,3].mean():.2%}; mean intensity {r[:,6].mean():.3f}; "
          f"pixels used in fit {r[:,7].mean():.1%}")
    print(f"  max |gt - mean(raw)| {r[:,4].max():.2f} levels; max |avg2[0] - (raw0+raw1)/2| {r[:,5].max():.2f} levels")
