"""Validation of the Frechet distances on DINOv2 and OpenPhenom features (brief 2026-12-10), with Inception FID for
comparison, all against every kept clean Hagen test tile (final_reference's view; the sweep's calibration, seed 42).
Checks, fixed before running (per extractor; the metric is used only if all hold):
  (1) halves: two disjoint seeded halves of the clean test tiles: FD(half A, half B) < FD(real noisy) / 3;
  (2) monotone: 1,024 seeded clean test tiles with Gaussian noise sigma 0.05, 0.1, 0.2 (model scale) and with Gaussian
      blur sigma 0.5, 1, 2 px: FD strictly rises from the uncorrupted subset through the three strengths, for each;
  (3) real noise: the same 1,024 tiles' short exposures (as denoise_eval.py pairs them): FD > 3 x the subset's.
Also the references for the sweep table: 1,024 seeded clean tiles of the 8 clean training fields, and the real noisy
tiles of (3). Prints and writes <out>/fd_validate.json.
    python fd_validate.py <out>"""
import json
import sys
from pathlib import Path

import torch
from torchvision.transforms.functional import gaussian_blur

sys.path.insert(0, str(Path(__file__).parent))
from denoise_eval import pairs   # the 1,024 seeded test pairs (noisy, clean)
from nrfm.config import load
from nrfm.datasets import hagen
from nrfm.metrics import FEATURES, frechet_stats, mean_cov

EXTRACTORS, N = ("inception", "dinov2", "openphenom"), 1024


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    cfg = load("configs/hagen.yaml", ["slug=fd-validate", "seed=42"])
    view = hagen.final_reference(cfg)["view"]
    feats = {e: FEATURES[e](view)[0].cpu() for e in EXTRACTORS}
    ref = {e: mean_cov(f) for e, f in feats.items()}
    fd = lambda images: {e: frechet_stats(*mean_cov(FEATURES[e](images)[0].cpu()), *ref[e]) for e in EXTRACTORS}
    perm = torch.randperm(len(view), generator=torch.Generator().manual_seed(cfg.seed))
    a, b = perm[: len(perm) // 2], perm[len(perm) // 2:]
    result = {"n_test_tiles": len(view), "halves": {e: frechet_stats(*mean_cov(feats[e][a]), *mean_cov(feats[e][b]))
                                                    for e in EXTRACTORS}}
    noisy, clean, sigma, _ = pairs(cfg)   # N seeded test tiles, model scale
    result["subset"] = fd(hagen.to_images(clean))
    result["noise"] = {s: fd(hagen.to_images(clean + s * torch.randn(clean.shape, generator=torch.Generator().manual_seed(1))))
                       for s in (0.05, 0.1, 0.2)}
    result["blur"] = {s: fd(hagen.to_images(gaussian_blur(clean, 2 * int(3 * s + 0.5) + 1, s))) for s in (0.5, 1.0, 2.0)}
    result["real_noisy"] = fd(hagen.to_images(noisy))
    train = hagen.tiles_of(hagen.clean_fields(hagen.load()[2], cfg), "clean", cfg, 0.0)
    pick = torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg.seed))[:N]
    result["clean_train_fields"] = fd(hagen.to_images(train[pick].crop().x))
    checks = {}
    for e in EXTRACTORS:
        rises = lambda d: all(x < y for x, y in zip([result["subset"][e], *[v[e] for v in d.values()]],
                                                   [v[e] for v in d.values()]))
        checks[e] = {"halves": result["halves"][e] < result["real_noisy"][e] / 3,
                     "noise_monotone": rises(result["noise"]), "blur_monotone": rises(result["blur"]),
                     "real_noise": result["real_noisy"][e] > 3 * result["subset"][e]}
    result["checks"], result["sigma"] = checks, sigma
    (out / "fd_validate.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
