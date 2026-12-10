"""Frechet distance on OpenPhenom features (src/nrfm/openphenom.py; src/nrfm/metrics.py: FEATURES, fd_reference,
fd_score, FINAL["fd_openphenom"]; scripts/eval/final_eval.py). Equivalence to the official predict, the input mapping
and its errors, determinism, the distance against a reference implementation, final_eval end to end on a 256 px
synthetic Hagen set, the config, and the dependency. Tests that run the encoder need its pinned weights (the Hugging
Face cache, or the network)."""
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy import linalg

from nrfm import metrics, openphenom
from nrfm.config import load
from nrfm.datasets import hagen
from nrfm.models import build as build_model, meanflow
from scripts.eval import final_eval as final_eval_script
from tests.test_hagen import SMALL, data_root  # noqa: F401  (the synthetic Hagen fixture)

FIXTURE = Path(__file__).parent / "reference" / "openphenom_predict.pt"


def fixture_inputs() -> torch.Tensor:
    """The inputs of FIXTURE: two seeded random tiles and a horizontal ramp, uint8 [3, 1, 256, 256]."""
    return torch.cat([torch.randint(0, 256, (2, 1, 256, 256), generator=torch.Generator().manual_seed(0), dtype=torch.uint8),
                      torch.linspace(0, 255, 256).round().to(torch.uint8).expand(1, 1, 256, 256).clone()])


def grey(n: int, seed: int) -> torch.Tensor:
    """n random model-scale tiles as to_images gives them: uint8 [n, 3, 256, 256], channels identical."""
    return hagen.to_images(torch.rand(n, 1, 256, 256, generator=torch.Generator().manual_seed(seed)) * 2 - 1)


# 1. Equivalence to the official MAEModel.predict

def check_against_official(atol: float):
    """FIXTURE holds the official MAEModel.predict at the pinned revision on fixture_inputs() (transformers 4.46.1,
    CPU); in one process the two are bitwise equal. Across machines CPU kernels may differ in the last bits: atol."""
    ref = torch.load(FIXTURE)
    x = fixture_inputs()
    assert ref["revision"] == openphenom.REVISION
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest() == ref["inputs_sha256"]
    torch.testing.assert_close(openphenom.predict(x).cpu(), ref["embeddings"], rtol=0, atol=atol)


def test_the_encoder_equals_the_official_predict_on_cpu(monkeypatch):
    monkeypatch.setattr(openphenom, "DEVICE", "cpu")
    openphenom.encoder.cache_clear()
    try:
        check_against_official(atol=1e-5)
    finally:
        openphenom.encoder.cache_clear()


@pytest.mark.gpu
def test_the_encoder_equals_the_official_predict_on_gpu():
    check_against_official(atol=1e-3)   # fp32 GPU kernels (TF32 is off: nrfm.data) against the CPU fixture


# 2. Input mapping, clipping, shapes

def test_model_scale_maps_linearly_onto_the_full_uint8_range():
    """OpenPhenom's card: uint8 images, divided by 255 in its Normalizer. Model scale -1 -> 0 and 1 -> 255, rounded."""
    x = torch.tensor([-1.0, -0.5, 0.0, 0.25, 1.0]).view(1, 1, 1, 5)
    assert hagen.to_images(x)[0, 0, 0].tolist() == [0, 64, 128, 159, 255]
    v = torch.linspace(-1, 1, 1001).view(1, 1, 1, -1)
    assert torch.equal(hagen.to_images(v)[0, 0, 0], ((v + 1) / 2 * 255).round().to(torch.uint8)[0, 0, 0])


def test_out_of_range_samples_clip_to_0_and_255():
    x = torch.tensor([-3.0, -1.0001, 1.0001, 7.0]).view(1, 1, 1, 4)
    assert hagen.to_images(x)[0, 0, 0].tolist() == [0, 0, 255, 255]


@pytest.mark.parametrize("bad", [torch.zeros(2, 1, 128, 128, dtype=torch.uint8), torch.zeros(2, 2, 256, 256, dtype=torch.uint8),
                                 torch.zeros(2, 1, 256, 256), torch.zeros(1, 256, 256, dtype=torch.uint8)])
def test_other_shapes_and_dtypes_raise_a_clear_error(bad):
    with pytest.raises(ValueError, match="OpenPhenom"):
        openphenom.features(bad)


def test_three_channel_input_must_be_grey():
    x = grey(2, 0).clone()
    x[:, 1] = 255 - x[:, 1]
    with pytest.raises(ValueError, match="grey channel repeated"):
        openphenom.features(x)


@pytest.mark.gpu
def test_features_feed_the_actin_channel_as_c_1():
    x = grey(2, 1)
    assert torch.equal(openphenom.features(x), openphenom.predict(x[:, :1].contiguous()))
    assert torch.equal(openphenom.features(x), openphenom.features(x[:, :1]))


# 3. Determinism

@pytest.mark.gpu
def test_features_repeat_exactly_and_do_not_depend_on_the_batch_size():
    x = grey(6, 2)
    a = openphenom.features(x, batch=6)
    assert a.shape == (6, 384) and torch.isfinite(a).all()
    assert torch.equal(a, openphenom.features(x, batch=6))
    for batch in (1, 4):   # other chunkings change the kernels' shapes: equal to float tolerance
        torch.testing.assert_close(openphenom.features(x, batch=batch), a, rtol=0, atol=1e-5)


# 4. The Frechet distance

def frechet_reference(mu1, s1, mu2, s2) -> float:
    """|mu1 - mu2|^2 + tr(s1 + s2 - 2 (s1^1/2 s2 s1^1/2)^1/2), via symmetric eigendecompositions (an independent route)."""
    w, v = np.linalg.eigh(s1)
    r1 = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.T
    w2 = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(w2, 0, None)).sum())


def test_frechet_matches_the_closed_form_for_gaussians():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    s1, s2 = a @ a.T + np.eye(6), b @ b.T + 0.5 * np.eye(6)
    mu1, mu2 = rng.normal(size=6), rng.normal(size=6)
    assert metrics.frechet_stats(mu1, s1, mu2, s2) == pytest.approx(frechet_reference(mu1, s1, mu2, s2), rel=1e-9)
    assert metrics.frechet_stats(mu1, s1, mu1, s1) == pytest.approx(0, abs=1e-9)


def test_fd_score_is_the_frechet_distance_of_the_fitted_gaussians(monkeypatch):
    monkeypatch.setitem(metrics.FEATURES, "openphenom", lambda images: (images.flatten(1).double(), None))
    g = torch.Generator().manual_seed(0)
    ref_view, view = torch.randn(4000, 1, 2, 2, generator=g), 0.7 * torch.randn(4000, 1, 2, 2, generator=g) + 0.3
    ref = {"fd": metrics.fd_reference(ref_view, ["openphenom"])}
    assert metrics.FINAL["fd_openphenom"](ref_view, None, None, None, ref, None)["fd_openphenom"] == pytest.approx(0, abs=1e-8)
    want = frechet_reference(*metrics.mean_cov(view.flatten(1)), *metrics.mean_cov(ref_view.flatten(1)))
    assert metrics.FINAL["fd_openphenom"](view, None, None, None, ref, None)["fd_openphenom"] == pytest.approx(want, rel=1e-8)
    assert want == pytest.approx(4 * (0.3 ** 2 + 0.3 ** 2), rel=0.1)   # the population value 4 (0.3^2 + (1 - 0.7)^2)


# 5. final_eval end to end (256 px synthetic Hagen tiles, the real encoder)

TILE = 256
BIG = [*SMALL, f"data.tile={TILE}", f"data.stride={TILE}", "data.fg_frac=0.05"]


def end_to_end(data_root, tmp_path, monkeypatch):  # noqa: F811
    """A tiny untrained run at 256 px, final_eval with and without fd_openphenom on the same saved samples. Returns the
    two runs files' records and how often the reference statistics were computed."""
    monkeypatch.setitem(meanflow.ARCHS, "hagen256", {**meanflow.CONFIG, "img_resolution": TILE, "in_channels": 1,
                                                    "out_channels": 1, "channel_mult": [1, 1], "attn_resolutions": [],
                                                    "model_channels": 8, "num_blocks": 1})
    monkeypatch.setitem(metrics.FEATURES, "inception", lambda images: (images.flatten(1).float()[:, :6], None))
    calls = []
    real = metrics.fd_reference
    monkeypatch.setattr(final_eval_script, "fd_reference", lambda view, names: calls.append(names) or real(view, names))
    cfg = load("configs/hagen.yaml", [*BIG, f"out_root={tmp_path}", f"runs_dir={tmp_path}"])
    torch.manual_seed(0)
    run = tmp_path / cfg.run_id
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    torch.save({"ema": build_model(cfg.model).state_dict(), "step": 3}, run / "ckpt.pt")
    common = ["final_eval.n_samples=8", "final_eval.steps=[1, 2]", "final_eval.seeds=[42]", "final_eval.nn_features=raw",
              "final_eval.nn_symmetries=false"]   # raw 256 px nearest neighbours in 8 symmetries need gigabytes
    final_eval_script.final_eval(run, [*common, "final_eval.metrics=[fid, spectral, energy_pixels, nn_similarity]",
                                       f"runs_dir={tmp_path / 'without'}"])
    final_eval_script.final_eval(run, [*common, f"runs_dir={tmp_path / 'with'}"])   # the config's metrics: with fd
    read = lambda d: [json.loads(line) for line in (d / "test.jsonl").read_text().splitlines()]
    return read(tmp_path / "without"), read(tmp_path / "with"), calls


def check_end_to_end(without, with_fd, calls):
    assert len(without) == len(with_fd) == 2 and calls == [["openphenom"]]   # computed once, reused for both settings
    for a, b in zip(without, with_fd):
        assert "fd_openphenom" not in a["metrics"] and np.isfinite(b["metrics"]["fd_openphenom"])
        assert "fd_openphenom" in b["evaluator"]["metrics"] and np.isfinite(b["metrics"]["spectral"])
        rest = {k: v for k, v in b["metrics"].items() if k != "fd_openphenom"}
        assert rest == a["metrics"]   # every other metric bitwise as before (the same saved samples)


def test_final_eval_scores_fd_openphenom_end_to_end_on_cpu(data_root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(openphenom, "DEVICE", "cpu")
    openphenom.encoder.cache_clear()
    try:
        check_end_to_end(*end_to_end(data_root, tmp_path, monkeypatch))
    finally:
        openphenom.encoder.cache_clear()


@pytest.mark.gpu
def test_final_eval_scores_fd_openphenom_end_to_end_on_gpu(data_root, tmp_path, monkeypatch):  # noqa: F811
    check_end_to_end(*end_to_end(data_root, tmp_path, monkeypatch))


# 6. Config and run ids

def test_hagen_config_lists_fd_openphenom_and_keeps_its_run_id():
    cfg = load("configs/hagen.yaml", ["slug=test"])
    assert "fd_openphenom" in cfg.final_eval["metrics"] and "fd_dinov2" not in cfg.final_eval["metrics"]
    without = load("configs/hagen.yaml", ["slug=test", "final_eval.metrics=[fid, precision_recall, energy_distance, nn_similarity]"])
    assert cfg.run_id == without.run_id   # final_eval is not part of run_id


# 7. Dependency and missing weights

def test_timm_and_the_hub_are_pinned_and_the_revision_is_a_commit():
    req = (Path(__file__).parents[1] / "requirements.txt").read_text()
    assert re.search(r"^timm==\d+\.\d+\.\d+", req, re.M) and re.search(r"^huggingface_hub==\d+\.\d+\.\d+", req, re.M)
    assert re.fullmatch(r"[0-9a-f]{40}", openphenom.REVISION) and re.fullmatch(r"[0-9a-f]{64}", openphenom.WEIGHTS_SHA256)


def test_missing_weights_raise_a_clear_error(monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise huggingface_hub.errors.LocalEntryNotFoundError("offline and not cached")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    openphenom.encoder.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="OpenPhenom weights unavailable"):
            openphenom.encoder()
    finally:
        openphenom.encoder.cache_clear()
