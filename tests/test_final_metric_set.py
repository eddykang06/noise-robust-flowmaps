"""The Hagen final-evaluation metric set (human, 2026-12-10): configs/hagen.yaml's metrics, pixel-only energy distance
(`energy_pixels`), nn_references encoding only the rows each reference keeps, and the spectral distance (`spectral`,
checked against the lead's reference script)."""
import numpy as np
import pytest
import torch

from nrfm import metrics
from nrfm.config import load
from nrfm.datasets import hagen
from nrfm.training import build_dataset
from scripts.eval import final_eval as final_eval_script
from tests.test_hagen import SMALL, config, data_root  # noqa: F401  (the synthetic Hagen fixture)


# 1. The config

def test_hagen_reports_fid_openphenom_spectral_pixel_energy_and_nearest_neighbours_only():
    cfg = load("configs/hagen.yaml", ["slug=test"])
    assert cfg.final_eval["metrics"] == ["fid", "fd_openphenom", "spectral", "energy_pixels", "nn_similarity"]
    old = load("configs/hagen.yaml", ["slug=test", "final_eval.metrics=[fid, precision_recall, energy_distance, nn_similarity]"])
    assert cfg.run_id == old.run_id   # final_eval is not part of run_id: existing runs keep their ids


# 2. Pixel-only energy distance

def test_energy_pixels_is_the_pixel_half_of_energy_distance_alone():
    g = torch.Generator().manual_seed(0)
    view = torch.randint(0, 256, (40, 3, 8, 8), generator=g, dtype=torch.uint8)
    ref = {"view": torch.randint(0, 256, (50, 3, 8, 8), generator=g, dtype=torch.uint8), "features": torch.randn(50, 4, generator=g)}
    feats = torch.randn(40, 4, generator=g)
    got = metrics.FINAL["energy_pixels"](view, feats, None, None, ref, None)
    assert got == {"energy_pixels": metrics.energy_scores(view, feats, ref)["energy_pixels"]}   # same key, bitwise value


# 3. nn_references encodes only the kept rows

def test_nn_references_encode_only_the_clean_rows_and_match_encoding_all_then_filtering(data_root, monkeypatch):  # noqa: F811
    cfg = config("final_eval.nn_symmetries=true")
    encoded = []
    raw = lambda x: (encoded.append(len(x)), x.flatten(1).float())[1]
    monkeypatch.setitem(final_eval_script.NN_FEATURES, "raw", raw)
    refs = final_eval_script.nn_references(cfg, "raw")
    data = build_dataset(cfg)
    clean = data.sigma == 0
    assert sum(encoded) == 8 * int(clean.sum()) < 8 * len(data)   # only clean rows, in 8 symmetries
    observed = hagen.build(cfg, torch.Generator().manual_seed(cfg.seed))   # the previous way: every row, then filter
    every = torch.cat([final_eval_script.symmetry(hagen.to_images(observed[rows].crop().x), k).flatten(1).float()
                       for k in range(8) for rows in torch.arange(len(observed)).split(final_eval_script.CHUNK)])
    assert torch.equal(refs["clean"], every[clean.repeat(8)])   # same rows, same order (symmetry-major)


# 4. The spectral distance

def lead_reference(x: np.ndarray, real: np.ndarray) -> float:
    """The lead's spec2.py (2026-12-10), verbatim but for the inputs: [N, 256, 256] model-scale arrays."""
    n = 256; fy, fx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    rad = np.sqrt(fx ** 2 + fy ** 2).round().astype(int).ravel(); B = 128
    cnt = np.bincount(rad, minlength=B)[:B]
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    edges = np.unique(np.round(np.logspace(0, np.log10(128), 21)).astype(int))

    def radial(x):
        tot = np.zeros(B)
        for c in np.array_split(x, max(1, len(x) // 128)):
            c = np.clip(c, -1, 1); c = (c - c.mean((1, 2), keepdims=True)) * win
            p = np.abs(np.fft.fft2(c)) ** 2
            for im in p: tot += np.bincount(rad, im.ravel(), minlength=B)[:B]
        return tot / len(x) / np.maximum(cnt, 1)

    def bands(P): return np.log10(np.array([P[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]))
    return float(np.mean(np.abs(bands(radial(x)) - bands(radial(real)))))


def smooth(n: int, seed: int, blur: float = 0.0) -> torch.Tensor:
    """n smooth random 256 x 256 model-scale images (low-passed noise), some values outside [-1, 1]; optional blur."""
    from torchvision.transforms.functional import gaussian_blur
    x = torch.randn(n, 1, 256, 256, generator=torch.Generator().manual_seed(seed))
    x = gaussian_blur(x, 9, 2.0) * 4
    return gaussian_blur(x, 2 * int(3 * blur + 0.5) + 1, blur) if blur else x


def test_spectral_distance_matches_the_lead_script():
    real, x = smooth(300, 0), smooth(200, 1, blur=1.0)
    reference = metrics.spectral_bands(*metrics.spectrum(real))
    got = metrics.FINAL["spectral"](None, None, None, None, {"spectrum": reference}, x)["spectral"]
    assert got == pytest.approx(lead_reference(x[:, 0].numpy(), real[:, 0].numpy()), rel=1e-12, abs=1e-12)


def test_spectral_bands_are_the_17_rounded_log_bands_and_identical_sets_score_zero():
    real = smooth(64, 2)
    assert len(metrics.spectral_bands(*metrics.spectrum(real))) == 17
    assert metrics.spectral_distance(real, metrics.spectral_bands(*metrics.spectrum(real))) == 0.0


def test_reference_spectrum_accumulates_over_chunks_exactly():
    real = smooth(300, 3)
    parts = [metrics.spectrum(real[i:i + 128]) for i in range(0, 300, 128)]
    whole = metrics.spectrum(real)
    np.testing.assert_allclose(sum(p[0] for p in parts), whole[0], rtol=1e-12)
    assert sum(p[1] for p in parts) == whole[1] == 300


def test_blur_and_noise_raise_the_spectral_distance():
    real = smooth(128, 4)
    reference = metrics.spectral_bands(*metrics.spectrum(real))
    clean = metrics.spectral_distance(smooth(128, 5), reference)
    blurred = metrics.spectral_distance(smooth(128, 5, blur=1.5), reference)
    noisy = metrics.spectral_distance(smooth(128, 5) + 0.1 * torch.randn(128, 1, 256, 256, generator=torch.Generator().manual_seed(6)),
                                      reference)
    assert clean < blurred and clean < noisy
