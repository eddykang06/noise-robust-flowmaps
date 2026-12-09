"""scripts/eval/final_eval.py and its metrics, on CPU: an untrained toy network written as a run
directory, small synthetic reference files under a temporary $NRFM_DATA, fake feature networks."""

import json
from types import SimpleNamespace
from dataclasses import asdict

import numpy as np
import pytest
import torch
import yaml

from scripts.eval.final_eval import final_eval, labels, nn_references
from nrfm.config import kwargs, load
from nrfm.data import Batch
from nrfm.datasets import imagenet, mnist, sha256, spiral
from nrfm.metrics import (FEATURES, class_score, energy_distance, fid_scores, frechet, frechet_stats, inception_score,
                         mean_cov, mean_distance, nn_scores, precision_recall)
from nrfm.similarity import cached_features
from nrfm.training import build_dataset
from nrfm.models import MODELS

SMALL = ["final_eval.n_samples=96", "final_eval.steps=[1, 2]"]


@pytest.fixture
def run_dir(tmp_path):
    """A spiral run directory: config and an untrained EMA network at step 7."""
    cfg = load("configs/imf.yaml", ["slug=test", f"out_root={tmp_path}", f"runs_dir={tmp_path}"])
    torch.manual_seed(0)
    net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    path = tmp_path / cfg.run_id
    path.mkdir()
    (path / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
    torch.save({"ema": net.state_dict(), "step": 7}, path / "ckpt.pt")
    return path


def records(tmp_path, runs: str) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / runs / "test.jsonl").read_text().splitlines()]


def test_one_record_per_setting_with_provenance(run_dir, tmp_path):
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a"])
    out = records(tmp_path, "a")
    assert [(r["setting"]["steps"], r["setting"]["omega"]) for r in out] == [(1, 1.0), (2, 1.0)]
    for r in out:
        assert r["kind"] == "final_eval" and r["run_id"] == run_dir.name and r["checkpoint_step"] == 7
        assert r["reference"] == {"seed": 20251203} and r["evaluator"]["metrics"] == ["wasserstein2", "nn_similarity"]
        assert r["setting"]["n_samples"] == 96 and set(r["metrics"]) >= {"wasserstein2", "wasserstein2_full"}


def test_rerun_appends_nothing_twice(run_dir, tmp_path):
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a"])
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a", "final_eval.steps=[1, 2, 4]"])
    assert [r["setting"]["steps"] for r in records(tmp_path, "a")] == [1, 2, 4]


def test_same_seed_same_scores_and_batch_size_invariant(run_dir, tmp_path):
    for runs, extra in [("a", []), ("b", []), ("c", ["sampler.batch=10"])]:
        final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/{runs}", *extra])
    a, b, c = (records(tmp_path, runs) for runs in "abc")
    assert [r["metrics"] for r in a] == [r["metrics"] for r in b]
    for ra, rc in zip(a, c):
        assert rc["metrics"] == pytest.approx(ra["metrics"], rel=1e-5)


def test_samples_are_saved_and_reused(run_dir, tmp_path, monkeypatch):
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a", "final_eval.steps=[1]"])
    saved = list((run_dir / "final_eval").glob("*.pt"))
    assert len(saved) == 1
    import scripts.eval.final_eval as script
    monkeypatch.setattr(script, "draw", lambda *a, **k: pytest.fail("sampled again"))
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/b", "final_eval.steps=[1]"])
    assert records(tmp_path, "a")[0]["metrics"] == records(tmp_path, "b")[0]["metrics"]


def test_imagenet_decoding_chunk_size_does_not_change_images(monkeypatch):
    class FakeVAE:  # per-sample deterministic, as a decoder in eval mode
        def decode(self, z):
            return SimpleNamespace(sample=torch.tanh(z[:, :3].repeat_interleave(8, -1).repeat_interleave(8, -2)))
    monkeypatch.setattr(imagenet, "vae", FakeVAE)
    x = torch.randn(37, 4, 32, 32, generator=torch.Generator().manual_seed(0))
    monkeypatch.setattr(imagenet, "BATCH", 16)
    a = imagenet.to_images(x)
    monkeypatch.setattr(imagenet, "BATCH", 5)
    b = imagenet.to_images(x)
    assert a.dtype == torch.uint8 and a.device.type == "cpu" and a.shape == (37, 3, 256, 256) and torch.equal(a, b)
def test_clear_errors_without_a_final_eval_section_or_reference(run_dir, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="no final_eval section"):
        final_eval(run_dir, [f"runs_dir={tmp_path}/a", "final_eval=null"])
    monkeypatch.delattr(spiral, "final_reference")   # as FMD: no protocol specified yet
    with pytest.raises(ValueError, match="spiral final evaluation not specified yet"):
        final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a"])


def test_class_balance_is_exact():
    cfg = load("configs/imagenet.yaml", ["slug=test"])
    assert torch.equal(labels(cfg, 50_000).cpu().bincount(), torch.full((1000,), 50))
    with pytest.raises(AssertionError, match="multiple"):
        labels(cfg, 50_001)
    assert labels(load("configs/imf.yaml", ["slug=test"]), 96) is None


def test_frechet_from_statistics():
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(4000, 3, generator=gen), torch.randn(4000, 3, generator=gen) + torch.tensor([1.0, 0, 0])
    assert frechet_stats(*mean_cov(a), *mean_cov(a)) == pytest.approx(0, abs=1e-9)
    assert frechet(a, b) == pytest.approx(1.0, abs=0.05)
    assert frechet(a, b) == frechet_stats(*mean_cov(a), *mean_cov(b))


def test_precision_recall_does_not_depend_on_the_batch():
    gen = torch.Generator().manual_seed(0)
    real, fake = torch.randn(300, 5, generator=gen), 1.5 * torch.randn(200, 5, generator=gen)
    assert precision_recall(real, fake, batch=7) == precision_recall(real, fake)


def test_inception_score_averages_splits_of_5000():
    probs = torch.softmax(3 * torch.randn(10_000, 8, generator=torch.Generator().manual_seed(0)), 1)
    assert inception_score(probs[:5000]) == class_score(probs[:5000])
    assert inception_score(probs) == pytest.approx((class_score(probs[:5000]) + class_score(probs[5000:])) / 2)


@pytest.fixture
def fake_features(monkeypatch):
    seen = []

    def features(images):
        seen.append(images)
        return images.flatten(1).float()[:, :6], None
    monkeypatch.setitem(FEATURES, "inception", features)
    monkeypatch.setitem(FEATURES, "mnist", features)
    return seen


def test_imagenet_reference_is_named_statistics_and_adm_features(tmp_path, monkeypatch, fake_features):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    rng = np.random.default_rng(0)
    (tmp_path / "adm").mkdir()
    arr = rng.integers(0, 256, (5, 8, 8, 3), dtype=np.uint8)
    np.savez(tmp_path / "adm" / "ref.npz", arr_0=arr, mu=np.arange(6.0), sigma=np.eye(6))
    np.savez(tmp_path / "imf.npz", ref_mu=np.ones(6), ref_sigma=2 * np.eye(6))   # iMF's keys
    cfg = load("configs/imagenet.yaml", ["slug=test", "final_eval.reference={stats: {imf: imf.npz, adm: adm/ref.npz}, "
                                                      "images: adm/ref.npz}"])
    ref = imagenet.final_reference(cfg)
    assert list(ref["stats"]) == ["imf", "adm"]
    assert np.array_equal(ref["stats"]["imf"][1], 2 * np.eye(6)) and np.array_equal(ref["stats"]["adm"][0], np.arange(6.0))
    assert torch.equal(fake_features[0], torch.from_numpy(arr).permute(0, 3, 1, 2))
    assert ref["shape"] == (4, 32, 32)
    assert ref["source"]["images"] == {"file": "adm/ref.npz", "sha256": sha256(tmp_path / "adm" / "ref.npz")}
    assert ref["source"]["imf"]["sha256"] == sha256(tmp_path / "imf.npz")


def test_fid_against_each_reference_first_is_primary():
    feats = torch.randn(4000, 3, generator=torch.Generator().manual_seed(0))
    mu, sigma = mean_cov(feats)
    out = fid_scores(feats, {"imf": (mu, sigma), "adm": (mu + np.array([1.0, 0, 0]), sigma)})
    assert out["fid"] == pytest.approx(0, abs=1e-9) and out["fid_adm"] == pytest.approx(1.0, abs=1e-9)


def test_guidance_interval_reaches_the_sampler(run_dir, tmp_path):
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a", "final_eval.steps=[1]", "final_eval.interval=[0.4, 0.65]"])
    sampler = records(tmp_path, "a")[0]["setting"]["sampler"]
    assert (sampler["t_min"], sampler["t_max"]) == (0.4, 0.65)


def test_mnist_reference_is_the_whole_split(tmp_path, monkeypatch, fake_features):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    (tmp_path / "mnist").mkdir()
    rng = np.random.default_rng(0)
    np.savez(tmp_path / "mnist" / "test.npz", images=rng.integers(0, 256, (30, 28, 28), dtype=np.uint8),
             labels=rng.integers(0, 10, 30, dtype=np.uint8))
    ref = mnist.final_reference(load("configs/mnist.yaml", ["slug=test"]))
    assert len(ref["features"]) == 30 and ref["shape"] == (1, 32, 32)
    assert np.allclose(ref["stats"]["test"][0], mean_cov(ref["features"])[0])


GAUSS = "corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"


def test_nn_references_are_the_clean_rows_and_the_noisy_rows_signals():
    cfg = load("configs/imf.yaml", ["slug=test", "data.n=500", GAUSS])
    refs = nn_references(cfg, "raw")
    data = build_dataset(cfg)
    signals = spiral.build(cfg, torch.Generator().manual_seed(cfg.seed)).x
    assert torch.equal(refs["clean"], data.x[data.sigma == 0])
    assert torch.equal(refs["noisy_signals"], signals[data.sigma > 0])
    assert not torch.equal(refs["noisy_signals"], data.x[data.sigma > 0])          # not the noisy observations
    assert list(nn_references(load("configs/imf.yaml", ["slug=test", "data.n=500"]), "raw")) == ["clean"]


def test_nn_scores_exact_values():
    ref = torch.tensor([[1.0, 0, 0], [0, 1, 0], [1, 1, 0]])
    view = torch.tensor([[2.0, 0, 0], [1, 2, 0], [1, 1, 1], [-1, 0, 0.1]])   # cosines 1, 3/sqrt 10, sqrt(2/3), 0
    out = nn_scores(view, {"features": "raw", "threshold": 0.95, "references": {"train": ref}})
    sims = torch.tensor([1.0, 3 / 10 ** 0.5, (2 / 3) ** 0.5, 0.0])
    assert torch.allclose(out["nn_train_similarity"], sims, atol=1e-6) and out["nn_train_index"].tolist() == [0, 2, 2, 1]
    assert out["nn_train_median"] == pytest.approx(float(np.quantile(sims.double().numpy(), 0.5)), abs=1e-6)
    assert out["nn_train_above"] == 0.25


def test_final_eval_records_nn_summary_and_saves_per_sample_arrays(run_dir, tmp_path):
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a", "final_eval.steps=[1]"])
    r = records(tmp_path, "a")[0]
    assert {"nn_clean_median", "nn_clean_p90", "nn_clean_p99", "nn_clean_above"} <= set(r["metrics"])
    arrays = np.load(r["arrays"])
    assert arrays["nn_clean_similarity"].shape == (96,) and arrays["nn_clean_index"].shape == (96,)
    assert np.median(arrays["nn_clean_similarity"]) == pytest.approx(r["metrics"]["nn_clean_median"], abs=1e-6)


def test_imagenet_nn_features_are_cached_once_and_picked_by_row(tmp_path, monkeypatch):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    (tmp_path / "imagenet" / "hf" / "data").mkdir(parents=True)
    (tmp_path / "imagenet" / "hf" / "data" / "train-00000-of-00001.parquet").write_bytes(b"x")
    np.save(tmp_path / "imagenet" / "train_labels.npy", np.zeros(10, dtype=np.int64))   # 10 training rows
    images = torch.arange(10 * 3 * 2 * 2, dtype=torch.uint8).view(10, 3, 2, 2)
    monkeypatch.setattr(imagenet, "real", lambda split, start=0: iter(images.split(4)[start:]))
    observed = Batch(x=torch.zeros(3, 4, 32, 32), sigma=torch.zeros(3), index=torch.tensor([7, 2, 9]))
    cfg = load("configs/imagenet.yaml", ["slug=test"])
    feats = imagenet.nn_features(cfg, observed, "raw")
    assert torch.equal(feats, images[[7, 2, 9]].flatten(1).float())
    monkeypatch.setattr(imagenet, "real", lambda split, start=0: pytest.fail("features recomputed"))
    assert torch.equal(imagenet.nn_features(cfg, observed, "raw"), feats)
    assert len(list((tmp_path / "imagenet" / "nn").glob("raw-*.npy"))) == 1


def test_run_dirs_from_before_the_corruption_pipeline_are_refused(run_dir):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg["corruption"] = {"name": "none"}                       # the schema before #11
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="predates the corruption pipeline"):
        final_eval(run_dir, SMALL)


def test_cached_features_resume_after_a_crash_equals_an_uninterrupted_run(tmp_path):
    chunks = [torch.full((2, 3), float(i)) for i in range(5)]
    stream = lambda start: iter(chunks[start:])
    whole = cached_features(stream, "raw", tmp_path / "whole.npy", 10)

    path = tmp_path / "f.npy"
    parts = path.with_suffix(".parts")
    parts.mkdir()
    for i in range(2):                                   # two complete parts, then a crash mid-save
        np.save(parts / f"{i:06d}.npy", chunks[i].numpy())
    np.save(parts / "000002.tmp.npy", chunks[2].numpy()[:1])
    starts = []
    resumed = cached_features(lambda start: starts.append(start) or stream(start), "raw", path, 10)
    assert starts == [2] and np.array_equal(resumed, whole) and not parts.exists()


def test_cached_features_refuses_a_row_count_mismatch(tmp_path):
    with pytest.raises(AssertionError, match="feature rows"):
        cached_features(lambda start: iter([torch.zeros(3, 2)][start:]), "raw", tmp_path / "f.npy", 4)


def test_energy_distance_is_about_zero_for_one_distribution():
    gen = torch.Generator().manual_seed(0)
    x, y = torch.randn(2000, 5, generator=gen), torch.randn(2000, 5, generator=gen)
    assert abs(energy_distance(x, y)) < 0.02
    assert -0.01 < energy_distance(x, x.clone()) < 0   # identical sets: exactly -2 E|X - X'| / n


def test_energy_distance_of_a_known_shift():
    """N(0, 1) against N(1, 1) in 1-D: 2 E|Z| - 2 E|X - X'| with Z ~ N(1, 2) and E|X - X'| = 2 / sqrt(pi)."""
    from math import erf, exp, pi, sqrt
    gen = torch.Generator().manual_seed(1)
    x, y = torch.randn(4000, 1, generator=gen, dtype=torch.float64), 1 + torch.randn(4000, 1, generator=gen, dtype=torch.float64)
    e_z = sqrt(2) * sqrt(2 / pi) * exp(-1 / 4) + (1 - 2 * 0.5 * (1 + erf(-1 / 2)))   # E|N(1, 2)|: Phi(-1/sqrt 2)
    assert energy_distance(x, y) == pytest.approx(2 * e_z - 4 / sqrt(pi), abs=0.03)


def test_mean_distance_does_not_depend_on_the_chunk():
    x = torch.randn(300, 7, generator=torch.Generator().manual_seed(2))
    assert mean_distance(x, batch=17) == pytest.approx(mean_distance(x, batch=1024), rel=1e-6)
    assert mean_distance(x, x[:50], batch=17) == pytest.approx(mean_distance(x, x[:50]), rel=1e-6)


def test_sampling_seeds_give_one_record_each_and_different_samples(run_dir, tmp_path):
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a", "final_eval.steps=[1]", "final_eval.seeds=[1, 2]"])
    out = records(tmp_path, "a")
    assert [r["setting"]["seed"] for r in out] == [1, 2]
    assert out[0]["metrics"]["wasserstein2"] != out[1]["metrics"]["wasserstein2"]
    final_eval(run_dir, [*SMALL, f"runs_dir={tmp_path}/a", "final_eval.steps=[1]", "final_eval.seeds=[1, 2]"])
    assert len(records(tmp_path, "a")) == 2   # rerun: each seed's setting is already recorded


def test_a_saved_predictor_round_trips_and_reads_the_samples(tmp_path):
    from nrfm.sigma_estimator import ESTIMATORS, load_predictor, residual_sigma, split
    torch.manual_seed(0)
    g = ESTIMATORS["cnn"]((1, 16, 16), False)
    torch.save({"sigma_hat": torch.zeros(3), "predictor": {"state": g.state_dict(), "name": "cnn", "shape": (1, 16, 16),
                                                           "uncertainty": False}}, tmp_path / "labels.pt")
    loaded = load_predictor(tmp_path / "labels.pt", "cpu")
    x = torch.randn(10, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        expected = split(g(x))[0].exp()
    assert torch.allclose(residual_sigma(loaded, x, batch=3), expected)
