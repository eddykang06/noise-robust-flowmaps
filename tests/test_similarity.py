"""Nearest-neighbour similarity (src/nrfm/similarity.py, scripts/eval/nn_similarity.py) on CPU, with values
known in closed form. DINOv2 needs its weights and a GPU, so it is checked by a separate job."""

import json
import math

import numpy as np
import pytest
import torch

from scripts.eval.nn_similarity import main
from nrfm.datasets import mnist
from nrfm.similarity import load_array, nn_similarity

REF = torch.tensor([[1.0, 0, 0], [0, 1, 0], [1, 1, 0]])
SAMPLES = torch.tensor([[2.0, 0, 0], [1, 2, 0], [1, 1, 1], [-1, 0, 0.1]])
SIM = torch.tensor([1.0, 3 / math.sqrt(10), math.sqrt(2 / 3), 0.0])  # cosines to e1, (1,1,0), (1,1,0), e2
INDEX = torch.tensor([0, 2, 2, 1])


def test_hand_built_nearest_neighbours():
    sim, index = nn_similarity(SAMPLES, REF, "raw")
    assert torch.allclose(sim, SIM, atol=1e-6) and torch.equal(index, INDEX)


def test_reference_chunks_and_batches_give_the_same_answer():
    sim, index = nn_similarity(SAMPLES, [REF[:1], REF[1:2], REF[2:]], "raw", batch=1)
    assert torch.allclose(sim, SIM, atol=1e-6) and torch.equal(index, INDEX)


def test_self_similarity_is_one_and_deterministic():
    x = torch.randn(300, 16, generator=torch.Generator().manual_seed(0))
    sim, index = nn_similarity(x, x.split(128), "raw")
    assert torch.allclose(sim, torch.ones(300), atol=1e-6) and torch.equal(index, torch.arange(300))
    again = nn_similarity(x, x.split(128), "raw")
    assert torch.equal(sim, again[0]) and torch.equal(index, again[1])


def images() -> torch.Tensor:
    """Four uint8 images, each one bright pixel at its own position: orthogonal as raw vectors."""
    x = torch.zeros(4, 3, 2, 2, dtype=torch.uint8)
    for k in range(4):
        x[k, k % 3, k // 2, k % 2] = 200
    return x


def test_known_duplicates_and_non_duplicates():
    ref = images()
    mix = ref[0].clone()
    mix[1, 0, 1] = 100                                  # half of image 1's pixel: cosine 2/sqrt(5) to image 0
    sim, index = nn_similarity(torch.stack([ref[2], mix]), ref, "raw")
    assert torch.allclose(sim, torch.tensor([1.0, 2 / math.sqrt(5)]), atol=1e-6) and index.tolist() == [2, 0]


def test_files_load_as_nchw_images_or_vectors(tmp_path):
    np.savez(tmp_path / "a.npz", arr_0=images().permute(0, 2, 3, 1).numpy())
    torch.save({"x": SAMPLES, "y": None}, tmp_path / "b.pt")
    assert torch.equal(load_array(tmp_path / "a.npz"), images())
    assert torch.equal(load_array(tmp_path / "b.pt"), SAMPLES)


def test_script_writes_similarities_summary_and_histogram(tmp_path):
    ref = images()
    np.savez(tmp_path / "ref.npz", ref.numpy())
    np.savez(tmp_path / "copies.npz", ref[[3, 1]].permute(0, 2, 3, 1).numpy())
    np.savez(tmp_path / "other.npz", torch.full((2, 3, 2, 2), 50, dtype=torch.uint8).numpy())
    summary = main([tmp_path / "copies.npz", tmp_path / "other.npz"], str(tmp_path / "ref.npz"), "raw",
                   tmp_path / "out", 0.95)
    out = np.load(tmp_path / "out" / "copies.npz")
    assert np.allclose(out["similarity"], 1, atol=1e-6) and out["index"].tolist() == [3, 1]
    assert summary["copies"]["frac_above"] == 1.0 and summary["other"]["frac_above"] == 0.0
    assert summary["other"]["median"] == pytest.approx(1 / math.sqrt(12), abs=1e-6)  # flat image vs one pixel
    assert json.loads((tmp_path / "out" / "summary.json").read_text()) == summary
    assert (tmp_path / "out" / "histogram.png").stat().st_size > 0


def test_reference_from_a_dataset_split(tmp_path, monkeypatch):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    (tmp_path / "mnist").mkdir()
    rng = np.random.default_rng(0)
    np.savez(tmp_path / "mnist" / "test.npz", images=rng.integers(0, 256, (20, 28, 28), dtype=np.uint8),
             labels=rng.integers(0, 10, 20, dtype=np.uint8))
    test = next(mnist.real("test"))
    np.savez(tmp_path / "s.npz", test[[7, 3]].numpy())
    main([tmp_path / "s.npz"], "mnist:test", "raw", tmp_path / "out", 0.95)
    out = np.load(tmp_path / "out" / "s.npz")
    assert np.allclose(out["similarity"], 1, atol=1e-6) and out["index"].tolist() == [7, 3]
