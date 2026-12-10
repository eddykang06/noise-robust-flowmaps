"""End-to-end training on the GPU, in a temporary directory.

These check the pipeline, not iMF's hyperparameters: they shorten training and
use lr 1e-3 and EMA 0.99 so a few thousand steps suffice.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from nrfm.config import load
from nrfm.metrics import wasserstein2
from nrfm.training import evaluate, load_run, reference, train

pytestmark = pytest.mark.gpu
FAST = ["train.steps=4000", "train.eval_every=2000", "train.lr=1.0e-3", "train.ema=0.99"]


@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


def run(tmp: Path, name: str, extra=(), config="configs/imf.yaml"):
    cfg = load(config, ["slug=test", f"out_root={tmp}/{name}", f"runs_dir={tmp}", *FAST, *extra])
    train(cfg)
    return cfg


def metrics(tmp: Path, name: str) -> list[dict]:
    """The metrics of every record written by run `name`, in order."""
    records = map(json.loads, (tmp / "test.jsonl").read_text().splitlines())
    return [r["metrics"] for r in records if r["config"]["out_root"] == f"{tmp}/{name}"]


@pytest.fixture(scope="module")
def reference_run(tmp):
    run(tmp, "a")
    return metrics(tmp, "a")


def test_identical_runs_are_bitwise_reproducible(tmp, reference_run):
    run(tmp, "b")
    assert len(reference_run) == 2 and metrics(tmp, "b") == reference_run


def test_learns_the_spiral_in_one_step(reference_run):
    """One step moves the prior most of the way onto the spiral, in all dimensions."""
    ref = reference(load("configs/imf.yaml", ["slug=test"])).x
    prior = wasserstein2(torch.randn(ref.shape, generator=torch.Generator().manual_seed(6)), ref)
    assert reference_run[-1]["wasserstein2_full@1"] < 0.5 * prior, (reference_run[-1], prior)


def test_toy_run_writes_true_vs_generated_figure(tmp, reference_run):
    cfg = load("configs/imf.yaml", ["slug=test", f"out_root={tmp}/a", f"runs_dir={tmp}", *FAST])
    assert (Path(cfg.out_root) / cfg.slug / cfg.run_id / "true-vs-generated.png").stat().st_size > 0


def test_interrupted_run_resumes_bitwise(tmp, reference_run, monkeypatch):
    real_save = torch.save

    def save_then_interrupt(obj, path):
        real_save(obj, path)
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", save_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(tmp, "resume")
    monkeypatch.undo()
    cfg = run(tmp, "resume")
    assert metrics(tmp, "resume")[-1] == reference_run[-1]

    _, net, _ = load_run(Path(cfg.out_root) / cfg.slug / cfg.run_id)
    assert evaluate(net, cfg, reference(cfg).to("cuda")) == reference_run[-1]


COND = ["model.num_classes=2", "objective.guidance=true"]
GAUSSIAN = "corruption={clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 0.3}]}"
UNIFORM = "corruption={clean_frac: 0.75, ops: [{name: additive, noise: uniform, sigma: 0.3}]}"
SEEDED = "corruption={clean_frac: 0.75, ops: [{name: additive, noise: gaussian, sigma: 0.3, seed: 7}]}"  # per-sample seeded noise


@pytest.mark.parametrize("name, extra, config", [
    ("conditional", [], "configs/imf.yaml"),
    ("noise-robust-conditional", [GAUSSIAN], "configs/noise_robust_imf.yaml"),
])
def test_conditional_run_follows_the_requested_arm(tmp, name, extra, config):
    """Trained on arm labels, the samples land on the requested arm, with and without guidance,
    and on the spiral (the same bound as the unconditional one-step test). Ignoring the labels
    scores 0.5; after 4,000 steps the samples' blur caps the score (true spiral points blurred
    to the 2-step samples' in-plane W2 of ~0.2 score 0.86; GPU check 60842135 measured
    0.67-0.71 at 1 step and 0.84-0.87 at 2 steps)."""
    cfg = run(tmp, name, [*COND, "sampler.omega=[1.0, 2.0]", "train.eval_every=4000", "metric.n_samples=1024", *extra],
              config)  # one evaluation, on 1,024 samples: keeps the GPU job short
    last = metrics(tmp, name)[-1]
    assert min(last[f"arm_accuracy@1_w{w}"] for w in (1, 2)) > 0.6, last
    assert min(last[f"arm_accuracy@2_w{w}"] for w in (1, 2)) > 0.75, last
    ref = reference(cfg).x
    prior = wasserstein2(torch.randn(ref.shape, generator=torch.Generator().manual_seed(6)), ref)
    assert last["wasserstein2_full@2_w1"] < 0.5 * prior, (last, prior)


@pytest.mark.parametrize("name, extra, config", [
    ("gaussian", [GAUSSIAN], "configs/imf.yaml"),
    ("clean-only", [GAUSSIAN, "data.keep_noisy=false"], "configs/imf.yaml"),
    ("noise-robust-gaussian", [GAUSSIAN], "configs/noise_robust_imf.yaml"),
    ("noise-robust-uniform", [UNIFORM], "configs/noise_robust_imf.yaml"),
    ("naive", [GAUSSIAN, "data.as_clean=true", "objective.nongaussian=as_gaussian"], "configs/noise_robust_imf.yaml"),
    ("bf16", ["train.precision=bf16"], "configs/imf.yaml"),
    ("2-D", ["data.dim=2", "model.dim=2"], "configs/imf.yaml"),
])
def test_arms_run(tmp, name, extra, config):
    run(tmp, name, ["train.steps=300", "train.eval_every=300", *extra], config)
    last = metrics(tmp, name)[-1]
    assert all(math.isfinite(m) for m in last.values())
    assert ("off_plane_rms@1" in last) == ("wasserstein2_full@1" in last) == (name != "2-D")


def test_rank_batch_splits_the_global_batch():
    from nrfm.training import rank_batch

    for n, world in [(1024, 8), (1024, 6), (1024, 1), (7, 3), (3, 3)]:
        sizes = [rank_batch(n, world, r) for r in range(world)]
        assert sum(sizes) == n
        assert max(sizes) - min(sizes) <= 1
        assert sizes == sorted(sizes, reverse=True)
    assert [rank_batch(1024, 6, r) for r in range(6)] == [171, 171, 171, 171, 170, 170]


def test_time_first_run_masks_nothing_and_resumes_bitwise(tmp, monkeypatch, capsys):
    """`train.sampling: time_first` on noisy data: every logged `valid` is 1, and a run interrupted at its
    first checkpoint resumes (sampler state included) to the same record as an uninterrupted one."""
    extra = [GAUSSIAN, "train.sampling=time_first", "train.steps=600", "train.eval_every=300", "train.log_every=100",
             "metric.n_samples=1024"]
    run(tmp, "time-first", extra, "configs/noise_robust_imf.yaml")
    out = capsys.readouterr().out
    assert "time_first sampling" in out and out.count("valid 1.0000") == 6 and "valid 0." not in out
    real_save = torch.save

    def save_then_interrupt(obj, path):
        real_save(obj, path)
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", save_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(tmp, "time-first-resume", extra, "configs/noise_robust_imf.yaml")
    monkeypatch.undo()
    run(tmp, "time-first-resume", extra, "configs/noise_robust_imf.yaml")
    assert metrics(tmp, "time-first-resume")[-1] == metrics(tmp, "time-first")[-1]


def test_write_manifest_writes_once_atomically_and_refuses_changed_files(tmp_path, monkeypatch):
    from nrfm.data import Batch
    from nrfm.datasets import sha256
    from nrfm.training import write_manifest
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    (tmp_path / "split.json").write_text("[0, 1]")
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test", "corruption={clean_frac: 0.5, split: split.json, "
                                                 "ops: [{name: additive, noise: gaussian, sigma: 1.0}]}"])
    data = Batch(x=torch.zeros(4, 2), sigma=torch.tensor([0.0, 0.0, 1.0, 1.0]))
    cache = tmp_path / "cache"
    cache.mkdir()
    write_manifest(cfg, cache, data)
    first = (cache / "manifest.json").read_text()
    record = json.loads(first)
    assert record["n"] == 4 and record["n_sigma_positive"] == 2 and list(record["files"]) == ["split.json"]
    assert [p.name for p in cache.iterdir()] == ["manifest.json"]  # no temp file left behind
    write_manifest(cfg, cache, data)
    assert (cache / "manifest.json").read_text() == first  # written once
    (tmp_path / "split.json").write_text("[0, 2]")
    sha256.cache_clear()  # checksums are cached per process; a later build is a new process
    with pytest.raises(ValueError, match="other versions"):
        write_manifest(cfg, cache, data)


def test_rejection_run_masks_nothing_and_resumes_bitwise(tmp, monkeypatch, capsys):
    """`train.sampling: rejection` on noisy data: every logged `valid` is 1, and a run interrupted at its
    first checkpoint resumes (sampler state included) to the same record as an uninterrupted one."""
    extra = [GAUSSIAN, "train.sampling=rejection", "train.steps=600", "train.eval_every=300", "train.log_every=100",
             "metric.n_samples=1024"]
    run(tmp, "rejection", extra, "configs/noise_robust_imf.yaml")
    out = capsys.readouterr().out
    assert "rejection sampling" in out and out.count("valid 1.0000") == 6 and "valid 0." not in out
    real_save = torch.save

    def save_then_interrupt(obj, path):
        real_save(obj, path)
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", save_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(tmp, "rejection-resume", extra, "configs/noise_robust_imf.yaml")
    monkeypatch.undo()
    run(tmp, "rejection-resume", extra, "configs/noise_robust_imf.yaml")
    assert metrics(tmp, "rejection-resume")[-1] == metrics(tmp, "rejection")[-1]


def test_phantom_run_trains_clean_images_at_the_noisy_runs_times_and_resumes_bitwise(tmp, monkeypatch, capsys):
    """`data.phantom_noisy` with rejection sampling: the run says so, every logged `valid` is 1 (every sample clean),
    and a run interrupted at its first checkpoint resumes (wrapper and sampler state included) to the same record as an
    uninterrupted one."""
    extra = [SEEDED, "train.sampling=rejection", "data.phantom_noisy=true", "train.steps=600", "train.eval_every=300",
             "train.log_every=100", "metric.n_samples=1024"]
    run(tmp, "phantom", extra, "configs/noise_robust_imf.yaml")
    out = capsys.readouterr().out
    assert "noisy (phantom:" in out and "rejection sampling" in out and out.count("valid 1.0000") == 6 and "valid 0." not in out
    real_save = torch.save

    def save_then_interrupt(obj, path):
        real_save(obj, path)
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", save_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(tmp, "phantom-resume", extra, "configs/noise_robust_imf.yaml")
    monkeypatch.undo()
    run(tmp, "phantom-resume", extra, "configs/noise_robust_imf.yaml")
    assert metrics(tmp, "phantom-resume")[-1] == metrics(tmp, "phantom")[-1]
