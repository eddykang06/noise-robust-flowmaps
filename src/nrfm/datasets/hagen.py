"""Hagen et al. 2021 (GigaScience, doi 10.5524/100888, CC0), 20x widefield BPAE actin (the paper's dataset 3, GigaDB
folder 04): 100 fields of view, each a high-SNR (clean) and a low-SNR (noisy) 2048 x 2048 uint16 exposure.

Split (`assemble`): fields that overlap (pairwise phase-correlation peak above OVERLAP on 4x-downsampled clean images)
are grouped, and groups go whole to one split: a seeded TEST_FIELDS test fields, the others train. Test fields are
never read by `build`. `data.clean_frac` of the train fields (seeded by the run's seed) give clean samples, the others
noisy ones; `data.keep_noisy: false` drops the noisy.

Calibration (`calibration`, per run): fit on the run's clean fields only (a seeded `data.clean_frac` of the train
fields), from their paired exposures; no exposure of another train field and no test field is read for it, so every run
with the same seed and clean_frac shares it. Transform: the low exposure is z ~ a Poisson(.) + N(., .) in counts, (a, b)
fit pooled over the clean fields from var(low - prediction) against the prediction, where per field low ~ alpha high + beta (least squares on 8 x 8-binned
means of the brighter half). A clean sample is GAT(alpha high + beta), a noisy one GAT(low), with the generalized
Anscombe transform GAT(z) = (2 / a) sqrt(max(a z + 3a^2/8 + b, 0)) (noise ~ N(0, 1)); one global affine map, fit on the
clean fields (their 0.5th and 99.5th GAT percentiles to -1 and 1), puts every sample at unit scale. So a
noisy sample has sigma = 2 / (hi - lo), a clean one 0. Below the camera offset (a z + b < 0) the GAT is clipped at 0.

Tiles: `data.tile` squares at `data.stride`; a tile is kept if at least `data.fg_frac` of its pixels are foreground,
judged on the tile's own image. Clean: above m0 + 3 s, m0 the mode and s 1.4826 x the median deviation below it of
the clean fields' pixels. Noisy: after a NOISY_SMOOTH x NOISY_SMOOTH mean, above the threshold that gives the same
foreground-pixel share on the clean fields' low exposures, so
noisy and clean tiles of a field agree on keep/drop for 96-98% of tiles at f = 10-50% (job 62074471). The kept tiles are not materialized: `build` returns a
`Tiles` set that crops them from the transformed fields when moved to a device; the 8 dihedral symmetries come from
`train.dihedral`. With `corruption.ops: []`, as the noise is in the data, no corruption cache or manifest is written.
Test fields (references) are calibrated with the run's fit, each with its own rescale.
"""

import json
import types
import urllib.request
from dataclasses import dataclass, replace

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from nrfm.config import Config
from nrfm.data import Batch
from nrfm.datasets import root, sha256
from nrfm.plots import image_grid

PIXELS = True  # pixel images (after the variance-stabilizing transform)
ON_DEVICE = False
URL = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100888/04-actin-20x-noise1"
FILES = {"clean": "actin-20x-noise1-highsnr.tif", "noisy": "actin-20x-noise1-lowsnr.tif"}
SEED, TEST_FIELDS, OVERLAP, NOISY_SMOOTH = 0, 20, 0.1, 9
DISPLAY = (-1.0, 1.0)
CHUNK = 256                     # tiles per feature pass (final_reference)


def download():
    out = root() / "hagen" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        if not (out / name).exists():
            urllib.request.urlretrieve(f"{URL}/{name}", out / name)


def pages(path) -> np.ndarray:
    im = Image.open(path)
    out = []
    for i in range(im.n_frames):
        im.seek(i)
        out.append(np.asarray(im, np.uint16))
    return np.stack(out)


def peak(a: np.ndarray, b: np.ndarray) -> float:
    """Height of the phase-correlation peak between two images (about 0 for unrelated images, 1 for shifted copies)."""
    f = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    return float(np.real(np.fft.ifft2(f / (np.abs(f) + 1e-12))).max())


def overlap_groups(clean: np.ndarray) -> list[list[int]]:
    small = [ndimage.zoom(x.astype(np.float32), 0.25, order=1) for x in clean]
    parent = list(range(len(small)))
    find = lambda i: i if parent[i] == i else find(parent[i])
    for i in range(len(small)):
        for j in range(i + 1, len(small)):
            if peak(small[i], small[j]) > OVERLAP:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(small)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


def split(groups: list[list[int]]) -> tuple[list[int], list[int]]:
    """Whole groups, in seeded order, to test until it holds TEST_FIELDS fields; the rest train."""
    test = []
    for k in np.random.default_rng(SEED).permutation(len(groups)):
        if len(test) + len(groups[k]) <= TEST_FIELDS:
            test += groups[k]
    train = sorted(i for g in groups for i in g if i not in test)
    return train, sorted(test)


def gat(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return 2 / a * np.sqrt(np.maximum(a * z + 3 * a * a / 8 + b, 0))


def bin8(x: np.ndarray) -> np.ndarray:
    h, w = x.shape[0] // 8 * 8, x.shape[1] // 8 * 8
    return x[:h, :w].reshape(h // 8, 8, w // 8, 8).mean((1, 3))


def mode_mad(v: np.ndarray) -> tuple[float, float]:
    hist, edges = np.histogram(v, 2000, range=tuple(np.quantile(v, [0.0005, 0.9])))
    m0 = (edges[hist.argmax()] + edges[hist.argmax() + 1]) / 2
    return float(m0), float(1.4826 * np.median(m0 - v[v < m0]))


def assemble():
    """The TIFFs -> <root>/hagen/{clean,noisy}.npy uint16 [field, H, W] and meta.json (the split; written last).
    Calibration is per run, from its clean fields only (`calibration`)."""
    d = root() / "hagen"
    high, low = pages(d / "raw" / FILES["clean"]), pages(d / "raw" / FILES["noisy"])
    groups = overlap_groups(high)
    train, test = split(groups)
    meta = {"groups": groups, "train": train, "test": test}
    np.save(d / "clean.npy", high)
    np.save(d / "noisy.npy", low)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def load():
    d = root() / "hagen"
    meta = json.loads((d / "meta.json").read_text())
    return np.load(d / "clean.npy", mmap_mode="r"), np.load(d / "noisy.npy", mmap_mode="r"), meta


def clean_fields(meta: dict, cfg: Config) -> list[int]:
    """The train fields that give clean samples: a seeded `data.clean_frac` of them (the run's seed), as `build` draws."""
    train = meta["train"]
    order = [train[i] for i in torch.randperm(len(train), generator=torch.Generator().manual_seed(cfg.seed))]
    return sorted(order[:round(cfg.data["clean_frac"] * len(train))])


def fit_rescale(high: np.ndarray, low: np.ndarray) -> list[float]:
    """low ~ alpha high + beta for one field's pair: least squares on 8 x 8-binned means of the brighter half."""
    bh, bl = bin8(high.astype(np.float64)), bin8(low.astype(np.float64))
    bright = bh > np.median(bh)
    return [float(v) for v in np.polyfit(bh[bright], bl[bright], 1)]


_CALIBRATIONS = {}


def calibration(cfg: Config) -> dict:
    """The transform's parameters, fit on the run's clean fields only (their paired exposures; no other field is
    read): per-field rescale, the noise fit (a, b), the affine map (lo, hi) and the foreground cuts. The same for
    every run with the same seed and clean_frac (cached). Test fields' rescale is added when their tiles are built."""
    key = (str(root()), cfg.seed, cfg.data["clean_frac"])
    if key in _CALIBRATIONS:
        return _CALIBRATIONS[key]
    high, low, meta = load()
    clean = clean_fields(meta, cfg)
    cal = {"rescale": {k: fit_rescale(np.asarray(high[k]), np.asarray(low[k])) for k in clean}}
    means, variances = [], []
    for k in clean:
        pred = cal["rescale"][k][0] * high[k].astype(np.float64) + cal["rescale"][k][1]
        res = low[k] - pred
        edges = np.quantile(pred, np.linspace(0, 1, 65))
        idx = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, 63).ravel()
        cnt = np.bincount(idx, minlength=64)
        ok = cnt > 0
        means.append(np.bincount(idx, pred.ravel(), 64)[ok] / cnt[ok])
        variances.append(np.bincount(idx, (res ** 2).ravel(), 64)[ok] / cnt[ok])
    cal["a"], cal["b"] = (float(v) for v in np.polyfit(np.concatenate(means), np.concatenate(variances), 1))
    f = np.concatenate([gat(cal["rescale"][k][0] * high[k].astype(np.float64) + cal["rescale"][k][1], cal["a"],
                            cal["b"])[::4, ::4].ravel() for k in clean])
    cal["lo"], cal["hi"] = (float(q) for q in np.quantile(f, [0.005, 0.995]))
    images = [transform(high[k], k, "clean", cal) for k in clean]
    m0, s = mode_mad(np.concatenate([x[::4, ::4].ravel() for x in images]))
    share = float(np.mean([(x > m0 + 3 * s).mean() for x in images]))
    smoothed = np.concatenate([observed(transform(low[k], k, "noisy", cal), "noisy")[::4, ::4].ravel() for k in clean])
    cal["cut"] = {"clean": m0 + 3 * s, "noisy": float(np.quantile(smoothed, 1 - share))}
    _CALIBRATIONS[key] = cal
    return cal


def transform(counts: np.ndarray, field: int, kind: str, cal: dict) -> np.ndarray:
    """One field's counts -> the model's float32 values: GAT (clean: of its expected low exposure), then the map."""
    z = counts.astype(np.float64)
    if kind == "clean":
        z = cal["rescale"][field][0] * z + cal["rescale"][field][1]
    f = gat(z, cal["a"], cal["b"])
    return (2 * (f - cal["lo"]) / (cal["hi"] - cal["lo"]) - 1).astype(np.float32)


def observed(x: np.ndarray, kind: str) -> np.ndarray:
    """What the foreground test sees: the image itself, or a noisy image after a NOISY_SMOOTH x NOISY_SMOOTH mean."""
    return ndimage.uniform_filter(x, NOISY_SMOOTH) if kind == "noisy" else x


def positions(x: np.ndarray, kind: str, cal: dict, tile: int, stride: int, fg_frac: float) -> np.ndarray:
    """(row, col) of the tiles of one transformed image kept by the foreground test."""
    fg = observed(x, kind) > cal["cut"][kind]
    c = np.pad(fg.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    rows = np.arange(0, x.shape[0] - tile + 1, stride)
    cols = np.arange(0, x.shape[1] - tile + 1, stride)
    i, j = np.meshgrid(rows, cols, indexing="ij")
    frac = (c[i + tile, j + tile] - c[i, j + tile] - c[i + tile, j] + c[i, j]) / tile ** 2
    keep = frac >= fg_frac
    return np.stack([i[keep], j[keep]], 1)


@dataclass
class Tiles:
    """Tiles cropped on demand from transformed fields: `fields` [F, 1, H, W], `pos` [N, 3] (field, row, col),
    `sigma` [N]. Indexing gives a subset; `.to(device)` crops it into a Batch, each `size` crop averaged over
    `average` x `average` blocks. `x` gives only the tiles' shape and device (for code that sizes or places things
    by it); reading values from it raises."""
    fields: torch.Tensor
    pos: torch.Tensor
    sigma: torch.Tensor
    size: int
    average: int = 1
    nongaussian: None = None

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, idx):
        return replace(self, pos=self.pos[idx], sigma=self.sigma[idx])

    @property
    def x(self):
        side = self.size // self.average
        return types.SimpleNamespace(shape=torch.Size((len(self), self.fields.shape[1], side, side)),
                                     device=self.fields.device)

    def crop(self) -> Batch:
        t = self.size
        x = torch.stack([self.fields[f, :, i:i + t, j:j + t] for f, i, j in self.pos.tolist()]) if len(self) else \
            self.fields.new_zeros((0, self.fields.shape[1], t, t))
        return Batch(x=torch.nn.functional.avg_pool2d(x, self.average) if self.average > 1 else x, sigma=self.sigma)

    def to(self, device) -> Batch:
        return self.crop().to(device)


def tiles_of(fields: list[int], kind: str, cfg: Config, sigma: float) -> Tiles:
    """Kept tiles of transformed fields (the run's calibration); `sigma` is the per-pixel noise level of the field
    (data.average divides it: an f x f mean of white Gaussian noise has sigma / f). The filter and stride act on the
    `tile` crop. Clean fields not yet calibrated (test fields) get their rescale from their own pair here."""
    tile, stride, fg, f = cfg.data["tile"], cfg.data["stride"], cfg.data["fg_frac"], cfg.data.get("average", 1)
    high, low, _ = load()
    cal = calibration(cfg)
    if kind == "clean":
        for k in fields:
            if k not in cal["rescale"]:
                cal["rescale"][k] = fit_rescale(np.asarray(high[k]), np.asarray(low[k]))
    images = [transform(np.asarray((high if kind == "clean" else low)[k]), k, kind, cal) for k in fields]
    pos = [np.c_[np.full(len(p), n), p] for n, p in
           enumerate(positions(x, kind, cal, tile, stride, fg) for x in images)]
    pos = np.concatenate(pos) if pos else np.zeros((0, 3), np.int64)
    return Tiles(fields=torch.from_numpy(np.stack(images)[:, None]), pos=torch.from_numpy(pos).long(),
                 sigma=torch.full((len(pos),), sigma / f), size=tile, average=f)


def build(cfg: Config, gen: torch.Generator) -> Tiles:
    """The run's clean fields (clean tiles) and its other train fields (noisy tiles, sigma 2 / (hi - lo))."""
    _, _, meta = load()
    clean = clean_fields(meta, cfg)
    noisy = sorted(set(meta["train"]) - set(clean))
    cal = calibration(cfg)
    parts = [tiles_of(clean, "clean", cfg, 0.0)]
    if noisy:
        parts.append(tiles_of(noisy, "noisy", cfg, 2 / (cal["hi"] - cal["lo"])))
    offset = torch.tensor([0, *[len(p.fields) for p in parts[:-1]]]).cumsum(0)
    pos = torch.cat([p.pos + torch.tensor([o, 0, 0]) for p, o in zip(parts, offset)])
    return Tiles(fields=torch.cat([p.fields for p in parts]), pos=pos, sigma=torch.cat([p.sigma for p in parts]),
                 size=cfg.data["tile"], average=cfg.data.get("average", 1))


def reference(cfg: Config, n: int, gen: torch.Generator) -> Batch:
    """`n` seeded kept tiles of the clean test fields."""
    test = tiles_of(load()[2]["test"], "clean", cfg, 0.0)
    assert n <= len(test), f"metric.n_samples above the {len(test)} test tiles"
    return test[torch.randperm(len(test), generator=gen)[:n]].crop()


def final_reference(cfg: Config) -> dict:
    """Every kept clean test tile (the test fields' crops, `data.average` applied), as images (`view`, for pixel
    metrics), on the metric classifier's features, and as the banded radial power of the model-scale tiles (`spectrum`,
    for the spectral distance), cropped CHUNK tiles at a time."""
    from nrfm.metrics import FEATURES, mean_cov
    from nrfm.metrics import spectral_bands, spectrum
    test = tiles_of(load()[2]["test"], "clean", cfg, 0.0)
    view, power, count = [], 0.0, 0
    for rows in torch.arange(len(test)).split(CHUNK):
        x = test[rows].crop().x
        view.append(to_images(x))
        total, n = spectrum(x)
        power, count = power + total, count + n
    view = torch.cat(view)
    feats = torch.cat([FEATURES[cfg.metric["features"]](v)[0].cpu() for v in view.split(CHUNK)])
    mu, sigma = mean_cov(feats)
    path = root() / "hagen" / "meta.json"
    return {"stats": {"test": (mu, sigma)}, "features": feats, "view": view, "spectrum": spectral_bands(power, count),
            "shape": tuple(test.x.shape[1:]),
            "source": {"file": path.name, "sha256": sha256(path), "split": "test", "tiles": len(test)}}


def to_images(x: torch.Tensor) -> torch.Tensor:
    """Normalized values -> uint8 [B, 3, H, W] over the fixed range DISPLAY (figures and image metrics)."""
    lo, hi = DISPLAY
    return ((x.clamp(lo, hi) - lo) / (hi - lo) * 255).round().to(torch.uint8).expand(-1, 3, -1, -1)


def figure(cfg: Config, data, ref: Batch, generated: dict, path):
    image_grid(to_images(ref.x[:8]), {k: to_images(x[:8]) for k, x in generated.items()}, path)
