"""FMD (src/nrfm/datasets/fmd.py) on a small synthetic tree under a temporary $NRFM_DATA: two setups,
16 x 16 images, Poisson-Gaussian frames with known (a, b). Field 19 is absent on disk, so any read
of the test field fails."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from nrfm.config import load
from nrfm.datasets import fmd
from nrfm.training import build_dataset

A, B = 0.02, 0.0005
SETUPS = ["Confocal_MICE", "TwoPhoton_MICE"]


def frames(rng, signal, n):
    """n frames of a * Poisson(signal / a) + N(0, B) on the [0, 1] scale, as 8-bit."""
    z = A * rng.poisson(signal / A, (n, *signal.shape)) + rng.normal(0, B ** 0.5, (n, *signal.shape))
    return np.clip(np.round(z * 255), 0, 255).astype(np.uint8)


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    rng = np.random.default_rng(0)
    for setup in SETUPS:
        for field in [*fmd.TRAIN, fmd.VAL]:  # no field 19
            signal = 0.1 + 0.6 * rng.random((16, 16)) * (field / 20)
            raw = frames(rng, signal, fmd.FRAMES)
            d = tmp_path / "fmd" / "raw" / setup
            for i, frame in enumerate(raw):
                (d / "raw" / str(field)).mkdir(parents=True, exist_ok=True)
                Image.fromarray(frame).save(d / "raw" / str(field) / f"f{i:04d}.png")
            (d / "gt" / str(field)).mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.round(raw.mean(0)).astype(np.uint8)).save(d / "gt" / str(field) / "avg50.png")
        fmd.assemble(setup)
    return tmp_path


def config(*extra):
    return load("configs/fmd.yaml", ["slug=test", f"data.setups={SETUPS}", "data.crop=8", "model.num_classes=2", *extra])


def test_noise_fit_recovers_a_and_b():
    raw = frames(np.random.default_rng(1), np.linspace(0.05, 0.8, 4096).reshape(64, 64), 50)[None]
    a, b = fmd.fit_noise(raw)
    assert a == pytest.approx(A, rel=0.05) and b == pytest.approx(B, abs=2e-4)


def test_transform_stabilizes_variance_and_inverts():
    rng = np.random.default_rng(2)
    for level in (0.3, 0.6):  # 15 and 30 photons: the transform is accurate there
        z = frames(rng, np.full((64, 64), level), 50) / 255
        assert gat_var(z) == pytest.approx(1, abs=0.1)
    meta = {"a": A, "b": B, "shift": 3.0, "scale": 2.0}
    z = np.linspace(0.05, 1, 50)
    back = fmd.denormalize(fmd.normalize(np.round(z * 255).astype(np.uint8), meta), meta).flatten()
    assert torch.allclose(back, torch.from_numpy(np.round(z * 255) / 255), atol=1e-5)


def gat_var(z):
    return fmd.gat(z, A, B).var(0, ddof=1).mean()


def test_cache_skips_the_test_field_and_records_the_fit(data_root):
    raw, gt, meta = fmd.load("Confocal_MICE")
    assert meta["fields"] == [*range(1, 19), 20] and fmd.TEST not in meta["fields"]
    assert raw.shape == (19, 50, 16, 16) and gt.shape == (19, 16, 16)
    assert meta["a"] == pytest.approx(A, rel=0.1)


def test_split_is_disjoint_and_seeded():
    cfg = config()
    clean, noisy = fmd.split(cfg, torch.Generator().manual_seed(0))
    assert len(clean) == 3 and not set(clean) & set(noisy) and set(clean) | set(noisy) == set(range(1, 19))
    assert (clean, noisy) == fmd.split(cfg, torch.Generator().manual_seed(0))


@pytest.mark.parametrize("clean_sigma", ["zero", "calibrated"])
def test_build_gives_clean_tiles_and_noisy_frames_with_their_sigma(data_root, clean_sigma):
    cfg = config(f"data.clean_sigma={clean_sigma}")
    data = build_dataset(cfg)
    gen = torch.Generator().manual_seed(cfg.seed)
    n_clean, tiles_per = 3 * 4, 4                       # 16 x 16 images in 8 x 8 tiles
    expected = []
    for label, setup in enumerate(SETUPS):
        _, gt, meta = fmd.load(setup)
        clean, noisy = fmd.split(cfg, gen)
        sigma = 1 / meta["scale"]
        expected += [(fmd.tiles(fmd.normalize(np.asarray(gt[[meta["fields"].index(f) for f in clean]]), meta), 8),
                      0.0 if clean_sigma == "zero" else sigma / 50 ** 0.5, label), (None, sigma, label)]
    start = 0
    for x, sigma, label in expected:
        n = n_clean if x is not None else 15 * 50 * tiles_per
        part = data[start:start + n]
        assert torch.allclose(part.sigma, torch.full((n,), sigma)) and (part.cond == label).all()
        if x is not None:
            assert torch.equal(part.x, x)
        start += n
    assert start == len(data) and data.x.shape[1:] == (1, 8, 8)


def test_noise_must_come_from_the_data(data_root):
    cfg = config()
    with pytest.raises(ValueError, match="noise is in the data"):
        build_dataset(replace(cfg, corruption={"clean_frac": 0.5, "ops": [{"name": "additive", "noise": "gaussian",
                                                                           "sigma": 0.1}]}))


def test_reference_is_validation_tiles(data_root):
    cfg = config()
    ref = fmd.reference(cfg, 8, torch.Generator().manual_seed(0))
    assert len(ref) == 8 and (ref.sigma == 0).all() and set(ref.cond.tolist()) <= {0, 1}
    with pytest.raises(AssertionError):
        fmd.reference(cfg, 9, torch.Generator().manual_seed(0))
