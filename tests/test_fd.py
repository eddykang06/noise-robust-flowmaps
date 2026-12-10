"""Frechet distance on OpenPhenom features (src/nrfm/metrics.py: FEATURES, fd_reference, fd_score;
src/nrfm/openphenom.py). CPU: the uint8 mapping of the model scale and the distance itself with a stand-in extractor;
GPU: the pinned extractor's shape and determinism, and that OpenPhenom reads the first (actin) channel only."""
import pytest
import torch

from nrfm import metrics
from nrfm.datasets import hagen


def test_model_scale_maps_to_uint8_over_minus_one_to_one():
    x = torch.tensor([-2.0, -1.0, -0.5, 0.0, 1.0, 1.5]).view(1, 1, 1, 6)
    assert hagen.to_images(x)[0, :, 0].tolist() == [[0, 0, 64, 128, 255, 255]] * 3


def test_fd_is_zero_for_the_reference_and_the_squared_shift_for_a_translate(monkeypatch):
    monkeypatch.setitem(metrics.FEATURES, "openphenom", lambda images: (images.flatten(1).double(), None))
    view = torch.randn(500, 1, 2, 2, generator=torch.Generator().manual_seed(0))
    ref = {"fd": metrics.fd_reference(view, ["openphenom"])}
    assert metrics.FINAL["fd_openphenom"](view, None, None, None, ref)["fd_openphenom"] == pytest.approx(0, abs=1e-8)
    shift = torch.tensor([0.5, -1.0, 2.0, 0.0]).view(1, 1, 2, 2)   # same covariance, mean moved: FD = |shift|^2
    got = metrics.FINAL["fd_openphenom"](view + shift, None, None, None, ref)["fd_openphenom"]
    assert got == pytest.approx(float(shift.pow(2).sum()), rel=1e-6)


@pytest.mark.gpu
def test_openphenom_gives_fixed_size_deterministic_embeddings():
    x = torch.randint(0, 256, (3, 1, 256, 256), generator=torch.Generator().manual_seed(1), dtype=torch.uint8)
    images = x.expand(-1, 3, -1, -1)
    a, b = metrics.FEATURES["openphenom"](images)[0], metrics.FEATURES["openphenom"](images)[0]
    assert a.shape == (3, 384) and torch.isfinite(a).all() and torch.equal(a, b)


@pytest.mark.gpu
def test_openphenom_reads_the_actin_channel_alone():
    x = torch.randint(0, 256, (2, 3, 256, 256), generator=torch.Generator().manual_seed(2), dtype=torch.uint8)
    other = x.clone()
    other[:, 1:] = 255 - other[:, 1:]
    from nrfm import openphenom
    assert torch.equal(openphenom.features(x), openphenom.features(other))
    assert torch.equal(openphenom.features(x), openphenom.predict(x[:, :1].contiguous()))
