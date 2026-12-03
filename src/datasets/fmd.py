"""FMD fluorescence microscopy (Zhang et al., CVPR 2019, arXiv 1812.10366): real Poisson-Gaussian
noise, so the noise is in the data: `corruption.name` must be none and `build` returns the observed
images with each sample's sigma.

Each setup (`data.setups`; its index is the class label) has 20 fields of view, each 50 raw 8-bit
512 x 512 frames and their mean `avg50`. Field 19 is the standard test field and is never cached or
read here; field 20 is the validation field (`reference`). Of fields 1-18, a seeded `data.clean_fields`
per setup give their avg50 image (clean) and the others their raw frames (noisy). Images are tiled
into non-overlapping `data.crop` squares.

Noise model per setup, on the [0, 1] scale: z ~ a Poisson(y / a) + N(0, b), with (a, b) fit to each
pixel's temporal variance against its mean over the raw frames of fields 1-18 (`assemble`). The
generalized Anscombe transform f(z) = (2 / a) sqrt(max(a z + 3a^2/8 + b, 0)) makes the noise about
N(0, 1) (approximately at low counts), and x = (f - shift) / scale, with shift and scale the mean and
std of f(avg50) over fields 1-18, puts the data at unit scale. So a raw frame has sigma = 1 / scale and
an avg50 image 0 (`data.clean_sigma: zero`) or 1 / (scale sqrt 50) (`calibrated`). The transform and
its constants live only in this module.
"""

import json
import tarfile
import urllib.request
import numpy as np
import torch
from PIL import Image

from src.config import Config
from src.data import Batch
from src.datasets import root
from src.plots import image_grid

ON_DEVICE = False
DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
IDS = {  # the authors' Google Drive (yinhaoz/denoising-fluorescence, download_dataset.sh); wide-field excluded
    "Confocal_BPAE_B": "1juaumcGn5QlFRXRQyrqfbZBhF7oX__iW", "Confocal_BPAE_G": "1Zofz11VmI1JfRIMF7rq40RVjpzM6A9vg",
    "Confocal_BPAE_R": "1QoD_vMvFdFg7yREfen3t-SGLFcnLg9YQ", "Confocal_FISH": "1SxmsythWfxnfKJfGWpT_7Adebi8jUK98",
    "Confocal_MICE": "11aflcrcatFRkv7EabjWjdlpT0DYRbUDZ", "TwoPhoton_BPAE_B": "1yVD_H_ZfNNSma5vtHZM_DTnSv1Bo1tfk",
    "TwoPhoton_BPAE_G": "125nqTfQQG1-YVUs256b2vTwt4aUNCgBt", "TwoPhoton_BPAE_R": "1rwxG6LYcKeiBKNT3Oq9lvwKu8mV3rz9P",
    "TwoPhoton_MICE": "1lhsFAlXsXk26yqHzT0_-3R8MUb7G0NVa"}
TEST, VAL, TRAIN = 19, 20, range(1, 19)
FRAMES = 50
DISPLAY = (-1.0, 3.0)  # normalized values shown as 0..255 by `to_images`


def download(setup: str):
    """One setup's tar from the authors' Drive -> <root>/fmd/raw/<setup>/{raw,gt,avg*}/<field>/*.png."""
    out = root() / "fmd" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{setup}.tar"
    urllib.request.urlretrieve(DRIVE.format(IDS[setup]), path)
    with tarfile.open(path) as tar:
        tar.extractall(out, filter="data")
    path.unlink()


def fit_noise(raw: np.ndarray, bins: int = 64) -> tuple[float, float]:
    """(a, b) from frames [field, frame, H, W] in 0..255 on the [0, 1] scale: pixels binned by their
    temporal mean, each bin's mean variance against its mean intensity, least squares weighted by bin
    size, over bins with under 0.1% of frames clipped at 0 or 255. Dropping whole intensity bins, not
    single pixels that clipped, avoids selecting low-variance draws."""
    z = raw.astype(np.float64) / 255
    mean, var = z.mean(1).ravel(), z.var(1, ddof=1).ravel()
    clipped = ((raw == 0) | (raw == 255)).mean(1).ravel()
    idx = np.minimum((mean * bins).astype(int), bins - 1)
    count = np.bincount(idx, minlength=bins)
    ok = (count > 0) & (np.bincount(idx, clipped, bins) < 1e-3 * np.maximum(count, 1))
    m, v = (np.bincount(idx, w, bins)[ok] / count[ok] for w in (mean, var))
    a, b = np.polyfit(m, v, 1, w=np.sqrt(count[ok]))
    return float(a), float(b)


def gat(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return 2 / a * np.sqrt(np.maximum(a * z + 3 * a * a / 8 + b, 0))


def assemble(setup: str):
    """Fields 1-18 and 20 (never 19) -> <root>/fmd/<setup>/raw.npy uint8 [field, frame, 512, 512],
    gt.npy uint8 [field, 512, 512], meta.json (fields, a, b, shift, scale; written last)."""
    src, out = root() / "fmd" / "raw" / setup, root() / "fmd" / setup
    out.mkdir(parents=True, exist_ok=True)
    fields = [*TRAIN, VAL]
    read = lambda f: np.asarray(Image.open(f).convert("L"))
    raw = np.stack([np.stack([read(f) for f in sorted((src / "raw" / str(i)).glob("*.png"))]) for i in fields])
    gt = np.stack([read(src / "gt" / str(i) / "avg50.png") for i in fields])
    assert raw.shape[1] == FRAMES, raw.shape
    train = slice(0, len(TRAIN))
    a, b = fit_noise(raw[train])
    f = gat(gt[train] / 255, a, b)
    np.save(out / "raw.npy", raw)
    np.save(out / "gt.npy", gt)
    (out / "meta.json").write_text(json.dumps({"fields": fields, "a": a, "b": b, "shift": float(f.mean()),
                                               "scale": float(f.std())}))


def load(setup: str):
    d = root() / "fmd" / setup
    meta = json.loads((d / "meta.json").read_text())
    return np.load(d / "raw.npy", mmap_mode="r"), np.load(d / "gt.npy", mmap_mode="r"), meta


def normalize(images: np.ndarray, meta: dict) -> torch.Tensor:
    """uint8 images [..., H, W] -> normalized float32 [N, 1, H, W]."""
    x = (gat(images / 255, meta["a"], meta["b"]) - meta["shift"]) / meta["scale"]
    return torch.from_numpy(x.astype(np.float32)).reshape(-1, 1, *images.shape[-2:])


def denormalize(x: torch.Tensor, meta: dict) -> torch.Tensor:
    """The algebraic inverse of `normalize`, on the [0, 1] scale (where f > 0)."""
    f = x.double() * meta["scale"] + meta["shift"]
    a, b = meta["a"], meta["b"]
    return ((a * f / 2) ** 2 - 3 * a * a / 8 - b) / a


def tiles(x: torch.Tensor, crop: int) -> torch.Tensor:
    """[N, 1, H, W] -> its non-overlapping crop x crop tiles [N * (H // crop) * (W // crop), 1, crop, crop]."""
    n, c, h, w = x.shape
    x = x[..., :h // crop * crop, :w // crop * crop].reshape(n, c, h // crop, crop, w // crop, crop)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(-1, c, crop, crop)


def split(cfg: Config, gen: torch.Generator) -> tuple[list, list]:
    """Clean and noisy training fields of one setup: a seeded `data.clean_fields` of fields 1-18 clean."""
    order = [TRAIN[i] for i in torch.randperm(len(TRAIN), generator=gen)]
    k = cfg.data["clean_fields"]
    return sorted(order[:k]), sorted(order[k:])


def build(cfg: Config, corrupt, gen: torch.Generator) -> Batch:
    assert cfg.corruption["name"] == "none", "FMD's noise is in the data: set corruption.name to none"
    crop, out = cfg.data["crop"], []
    for label, setup in enumerate(cfg.data["setups"]):
        raw, gt, meta = load(setup)
        index = {f: i for i, f in enumerate(meta["fields"])}
        clean, noisy = split(cfg, gen)
        sigma = 1 / meta["scale"]
        clean_sigma = {"zero": 0.0, "calibrated": sigma / FRAMES ** 0.5}[cfg.data["clean_sigma"]]
        for fields, images, s in [(clean, gt, clean_sigma), (noisy, raw, sigma)]:
            x = tiles(normalize(np.asarray(images[[index[f] for f in fields]]), meta), crop)
            out.append(Batch(x=x, sigma=torch.full((len(x),), s), cond=torch.full((len(x),), label)))
    return Batch(**{k: torch.cat([getattr(b, k) for b in out]) for k in ("x", "sigma", "cond")})


def reference(cfg: Config, n: int, gen: torch.Generator) -> Batch:
    """`n` seeded tiles of the validation field's avg50 images, all setups pooled."""
    tiles_ = []
    for label, setup in enumerate(cfg.data["setups"]):
        _, gt, meta = load(setup)
        x = tiles(normalize(np.asarray(gt[meta["fields"].index(VAL)]), meta), cfg.data["crop"])
        tiles_.append(Batch(x=x, sigma=torch.zeros(len(x)), cond=torch.full((len(x),), label)))
    pool = Batch(**{k: torch.cat([getattr(b, k) for b in tiles_]) for k in ("x", "sigma", "cond")})
    assert n <= len(pool), f"metric.n_samples above the {len(pool)} validation tiles"
    return pool[torch.randperm(len(pool), generator=gen)[:n]]


def to_images(x: torch.Tensor) -> torch.Tensor:
    """Normalized (transformed) values -> uint8 [B, 3, H, W] over the fixed range DISPLAY, for figures
    and image metrics; not an inverse of the transform."""
    lo, hi = DISPLAY
    return ((x.clamp(lo, hi) - lo) / (hi - lo) * 255).round().to(torch.uint8).expand(-1, 3, -1, -1)


def figure(cfg: Config, data: Batch, ref: Batch, generated: dict, path):
    image_grid(to_images(ref.x[:8]), {k: to_images(x[:8]) for k, x in generated.items()}, path)
