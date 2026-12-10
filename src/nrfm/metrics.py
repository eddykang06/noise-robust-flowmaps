"""Sample-quality metrics; lower is better unless noted.

`METRICS[metric.name](cfg, generated, ref) -> dict` scores generated samples, one tensor per
sampler step count, against the clean reference:
- `wasserstein2` (the spiral): exact W2 in all D dimensions (`wasserstein2_full`), in the
  plane (`wasserstein2`), and the RMS off the plane (`off_plane_rms`, 0 for clean data).
  Class-conditional runs also get the share of samples on the requested arm, the arm of the
  nearest reference point in the plane (`arm_accuracy`; higher is better).
- `fid` (images): Frechet distance (`fid`), precision and recall (Kynkaanniemi et al. 2019,
  k = 3; higher is better), all on the features of `metric.features`, and the
  classifier's Inception-style score (`is`; higher is better). Class-conditional runs with
  `features: mnist` also get the classifier's accuracy on the requested labels (`accuracy`;
  higher is better).
Generated samples of a class-conditional run carry the reference's labels, in its order.

`FINAL[name](view, feats, probs, y, ref, x) -> dict` are scripts/eval/final_eval.py's metrics, on what
`final_features` returns for the samples (labels `y`, None if unconditional) against the
dataset's `final_reference(cfg)`. Image metrics follow ADM's evaluator (openai/guided-diffusion,
evaluations/evaluator.py): FID against each reference's stored statistics, the Inception score
averaged over splits of `IS_SPLIT`, and precision/recall with k = `PR_K` against the
reference's features. `energy_distance` (Szekely's, unbiased) is computed on those features and, when the reference
has a `view` (the reference set as the samples' view: images or points), on that view. `fd_openphenom` is FID's
Frechet distance on OpenPhenom embeddings (FEATURES) of the samples' images against the reference `view`'s
(`ref["fd"]`, from `fd_reference`); Inception features fit microscopy poorly. `energy_pixels` is the pixel half of
`energy_distance` alone (the same value and key). `spectral` compares the samples' model-scale tensor `x` with the
reference's banded radial power (`ref["spectrum"]`): the mean over bands of |log10 P_gen - log10 P_ref| (`spectrum`,
`spectral_bands`).
"""

from functools import cache

import numpy as np
import torch
from scipy import linalg
from scipy.optimize import linear_sum_assignment

from nrfm.data import DEVICE
from nrfm.embed import frame


def wasserstein2(a: torch.Tensor, b: torch.Tensor) -> float:
    """Exact W2 between two empirical distributions of equal size, on flattened
    samples. With uniform weights the optimal plan is a permutation, so it is the
    linear assignment on squared Euclidean distances."""
    assert len(a) == len(b), "W2 by assignment needs equal sample sizes"
    a, b = a.flatten(1).double().cpu(), b.flatten(1).double().cpu()
    cost = torch.cdist(a, b).square().numpy()
    rows, cols = linear_sum_assignment(cost)
    return float(cost[rows, cols].mean() ** 0.5)


def spiral_score(x: torch.Tensor, y, ref) -> dict:
    """W2 of samples `x` against the reference batch `ref`, in the plane and in all D dimensions,
    the RMS off the plane and, with requested labels `y`, the arm accuracy."""
    plane, framed = frame(ref.x)[:, :2], frame(x)
    out = {"wasserstein2": wasserstein2(framed[:, :2], plane)}
    if x.shape[1] > 2:
        out["wasserstein2_full"] = wasserstein2(x, ref.x)
        out["off_plane_rms"] = framed[:, 2:].square().mean().sqrt().item()
    if y is not None:
        nearest = torch.cdist(framed[:, :2].cpu(), plane.cpu()).argmin(1)
        out["arm_accuracy"] = (ref.cond.cpu()[nearest] == y.cpu()).float().mean().item()
    return out


def spiral_scores(cfg, generated: dict, ref) -> dict:
    y = ref.cond if cfg.objective["guidance"] else None
    return {f"{k}@{steps}": v for steps, x in generated.items() for k, v in spiral_score(x, y, ref).items()}


def mean_cov(feats: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    feats = feats.double().cpu().numpy()
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet_stats(mu1, sigma1, mu2, sigma2) -> float:
    """Frechet distance between Gaussians, as ADM's evaluator computes it."""
    root = linalg.sqrtm(sigma1 @ sigma2)
    if not np.isfinite(root).all():  # near-singular product: ADM's diagonal offset
        offset = 1e-6 * np.eye(len(sigma1))
        root = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(root.real))


def frechet(a: torch.Tensor, b: torch.Tensor) -> float:
    """Frechet distance between Gaussians fitted to two feature sets."""
    return frechet_stats(*mean_cov(a), *mean_cov(b))


def precision_recall(real: torch.Tensor, fake: torch.Tensor, k: int = 3, batch: int = 10000) -> tuple[float, float]:
    """Share of fake samples inside the real manifold (precision) and of real samples inside
    the fake one (recall); a manifold is the union of balls reaching each point's k-th neighbour.
    Distances are computed `batch` rows at a time."""
    def radii(points):
        return torch.cat([torch.cdist(b, points).kthvalue(k + 1, dim=1).values for b in points.split(batch)])  # +1: itself

    def covered(points, support):
        r = radii(support)
        return torch.cat([(torch.cdist(b, support) <= r).any(1) for b in points.split(batch)]).float().mean().item()
    real, fake = real.float().to(DEVICE), fake.float().to(DEVICE)
    return covered(fake, real), covered(real, fake)


def mean_distance(a: torch.Tensor, b: torch.Tensor | None = None, batch: int = 1024) -> float:
    """Mean Euclidean distance between the rows of a and b, `batch` rows at a time; with b None, over the pairs of
    distinct rows of a (the diagonal, exactly 0, excluded: a U-statistic)."""
    same, b = b is None, a if b is None else b
    total = 0.0
    for i in range(0, len(a), batch):
        x = a[i:i + batch].to(DEVICE).float()
        for j in range(0, len(b), batch):
            d = torch.cdist(x, b[j:j + batch].to(DEVICE).float())
            if same and i == j:
                d.fill_diagonal_(0)   # matmul-based cdist leaves rounding noise on the diagonal
            total += d.double().sum().item()
    return total / (len(a) * (len(a) - 1) if same else len(a) * len(b))


def energy_distance(x: torch.Tensor, y: torch.Tensor) -> float:
    """2 E|X - Y| - E|X - X'| - E|Y - Y'| between the rows of x and y (flattened), unbiased: the within-set means are
    U-statistics; 0 in expectation when x and y come from one distribution."""
    x, y = x.flatten(1), y.flatten(1)
    return 2 * mean_distance(x, y) - mean_distance(x) - mean_distance(y)


def energy_scores(view: torch.Tensor, feats: torch.Tensor, ref: dict) -> dict:
    """Energy distance on the metric's features (`energy_features`, against ref["features"]) and on the samples' view,
    images in [0, 1] or points (`energy_pixels`, against ref["view"] when the dataset gives one)."""
    pixels = lambda v: v.float() / 255 if v.dtype == torch.uint8 else v
    out = {"energy_features": energy_distance(feats, ref["features"])}
    if "view" in ref:
        out["energy_pixels"] = energy_distance(pixels(view), pixels(ref["view"]))
    return out


def class_score(probs: torch.Tensor) -> float:
    """exp E[KL(p(y|x) || p(y))]: the Inception score for Inception's classes."""
    probs = probs.double()
    return (probs * (probs.clamp_min(1e-12).log() - probs.mean(0).log())).sum(1).mean().exp().item()


@cache
def inception():
    """The FID Inception network as TorchScript (from StyleGAN2-ADA; scripts/prepare_data.py)."""
    from nrfm.datasets import root
    return torch.jit.load(root() / "weights" / "inception-2015-12-05.pt", map_location=DEVICE).eval()


@torch.no_grad()
def inception_features(images: torch.Tensor):
    net, feats, probs = inception(), [], []
    for chunk in images.split(250):
        chunk = chunk.to(DEVICE)
        feats.append(net(chunk, return_features=True))
        probs.append(net(chunk, no_output_bias=True))
    return torch.cat(feats), torch.cat(probs)


def mnist_features(images: torch.Tensor):
    from nrfm.datasets import mnist
    return mnist.classify(images)


def openphenom_features(images: torch.Tensor):
    """OpenPhenom-S/16 embeddings (nrfm.openphenom) of the first channel of uint8 images, 256 x 256; no probabilities."""
    from nrfm import openphenom
    return openphenom.features(images), None


FEATURES = {"inception": inception_features, "mnist": mnist_features, "openphenom": openphenom_features}


def image_scores(cfg, generated: dict, ref) -> dict:
    from nrfm.datasets import DATASETS
    to_images, features = DATASETS[cfg.data["name"]].to_images, FEATURES[cfg.metric["features"]]
    ref_feats, _ = features(to_images(ref.x))
    out = {}
    for steps, x in generated.items():
        feats, probs = features(to_images(x))
        out[f"fid@{steps}"] = frechet(feats, ref_feats)
        out[f"precision@{steps}"], out[f"recall@{steps}"] = precision_recall(ref_feats, feats)
        out[f"is@{steps}"] = class_score(probs)
        if cfg.metric["features"] == "mnist" and cfg.objective["guidance"]:
            out[f"accuracy@{steps}"] = (probs.argmax(1).cpu() == ref.cond.cpu()).float().mean().item()
    return out


METRICS = {"wasserstein2": spiral_scores, "fid": image_scores}

IS_SPLIT = 5000
PR_K = 3


def final_features(cfg, x: torch.Tensor):
    """(view, features, class probabilities) of samples `x`: for image datasets their images (decoded
    once) and those images' features and probabilities on `metric.features`; else x, x and None."""
    from nrfm.datasets import DATASETS
    dataset = DATASETS[cfg.data["name"]]
    if not hasattr(dataset, "to_images"):
        return x, x, None
    images = dataset.to_images(x)
    return images, *FEATURES[cfg.metric["features"]](images)


def nn_scores(view: torch.Tensor, nn: dict) -> dict:
    """Nearest-neighbour similarity of the samples (`view`: images or points) to each reference in
    `nn["references"]` (features on `nn["features"]`): median, 90th and 99th percentiles, the share
    above `nn["threshold"]`, and the per-sample similarity and neighbour index (tensors)."""
    from nrfm.similarity import NN_FEATURES, nearest
    s, out = NN_FEATURES[nn["features"]](view), {}
    for name, r in nn["references"].items():
        sim, index = nearest(s, r.split(65536))
        median, p90, p99 = np.quantile(sim.double().numpy(), [0.5, 0.9, 0.99])
        out |= {f"nn_{name}_median": float(median), f"nn_{name}_p90": float(p90), f"nn_{name}_p99": float(p99),
                f"nn_{name}_above": float((sim > nn["threshold"]).float().mean()),
                f"nn_{name}_similarity": sim, f"nn_{name}_index": index}
    return out


def fid_scores(feats: torch.Tensor, stats: dict) -> dict:
    """FID against each named reference's (mu, sigma): `fid` for the first (primary), `fid_<name>` for the rest."""
    mine = mean_cov(feats)
    return {"fid" if i == 0 else f"fid_{name}": frechet_stats(*mine, mu, sigma)
            for i, (name, (mu, sigma)) in enumerate(stats.items())}


def fd_reference(view: torch.Tensor, names) -> dict:
    """(mu, sigma) of the reference images `view` on each FEATURES extractor in `names` (final_eval's ref["fd"])."""
    return {name: mean_cov(FEATURES[name](view)[0]) for name in names}


def fd_score(view: torch.Tensor, name: str, ref: dict) -> dict:
    """Frechet distance of the samples' images to the reference on extractor `name` (FID's formula, other features)."""
    return {f"fd_{name}": frechet_stats(*mean_cov(FEATURES[name](view)[0]), *ref["fd"][name])}


def spectrum(x: torch.Tensor) -> tuple[np.ndarray, int]:
    """Radial power of model-scale images x [N, 1, n, n], summed over the images (and its count N): each image clipped to
    [-1, 1], its mean subtracted, times a 2D Hann window; |FFT|^2 summed per integer radius (cycles per image)."""
    n = x.shape[-1]
    f = np.fft.fftfreq(n) * n
    fy, fx = np.meshgrid(f, f, indexing="ij")
    rad = np.sqrt(fx ** 2 + fy ** 2).round().astype(int).ravel()
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    total = np.zeros(n // 2)
    images = x[:, 0].cpu().float().numpy()
    for c in np.array_split(images, max(1, len(images) // 128)):
        c = np.clip(c, -1, 1)
        c = (c - c.mean((1, 2), keepdims=True)) * win
        for p in np.abs(np.fft.fft2(c)) ** 2:
            total += np.bincount(rad, p.ravel(), minlength=n // 2)[:n // 2]
    return total, len(x)


def spectral_bands(total: np.ndarray, count: int) -> np.ndarray:
    """log10 of the mean radial power (per image, per radius) in bands: 21 log-spaced edges over 1 .. n/2 cycles,
    rounded to integers, duplicates dropped (17 bands at n = 256)."""
    b = len(total)
    f = np.fft.fftfreq(2 * b) * 2 * b
    fy, fx = np.meshgrid(f, f, indexing="ij")
    per_radius = np.bincount(np.sqrt(fx ** 2 + fy ** 2).round().astype(int).ravel(), minlength=b)[:b]
    power = total / count / np.maximum(per_radius, 1)
    edges = np.unique(np.round(np.logspace(0, np.log10(b), 21)).astype(int))
    return np.log10(np.array([power[a:z].mean() for a, z in zip(edges[:-1], edges[1:])]))


def spectral_distance(x: torch.Tensor, reference: np.ndarray) -> float:
    """Mean over bands of |log10 P(x) - log10 P(reference)| (`reference`: spectral_bands of the reference images)."""
    return float(np.mean(np.abs(spectral_bands(*spectrum(x)) - reference)))


def inception_score(probs: torch.Tensor) -> float:
    return float(np.mean([class_score(p) for p in probs.split(IS_SPLIT)]))


FINAL = {
    "wasserstein2": lambda view, feats, probs, y, ref, x: spiral_score(feats, y, ref["batch"]),
    "fid": lambda view, feats, probs, y, ref, x: fid_scores(feats, ref["stats"]),
    "is": lambda view, feats, probs, y, ref, x: {"is": inception_score(probs)},
    "precision_recall": lambda view, feats, probs, y, ref, x: dict(zip(("precision", "recall"),
                                                                      precision_recall(ref["features"], feats, PR_K))),
    "accuracy": lambda view, feats, probs, y, ref, x: {"accuracy": (probs.argmax(1).cpu() == y.cpu()).float().mean().item()},
    "nn_similarity": lambda view, feats, probs, y, ref, x: nn_scores(view, ref["nn"]),
    "energy_distance": lambda view, feats, probs, y, ref, x: energy_scores(view, feats, ref),
    "fd_openphenom": lambda view, feats, probs, y, ref, x: fd_score(view, "openphenom", ref),
    "energy_pixels": lambda view, feats, probs, y, ref, x: {"energy_pixels": energy_distance(
        *(v.float() / 255 if v.dtype == torch.uint8 else v for v in (view, ref["view"])))},
    "spectral": lambda view, feats, probs, y, ref, x: {"spectral": spectral_distance(x, ref["spectrum"])},
}
