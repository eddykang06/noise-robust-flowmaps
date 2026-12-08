import glob
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from nrfm.config import load
from nrfm.data import Batch
from nrfm.objectives.imf import sample_tr
from nrfm.objectives.noise_robust_mf import sample_tr_v0
from nrfm.path import noise_level
from nrfm.sigma_estimator import ESTIMATORS, PRIORS, S_MIN, fingerprint, fit, flow_schedule, label, loss, predict, validate
from nrfm.training import build_dataset
from tests.test_datasets import data_root  # noqa: F401  (synthetic MNIST and ImageNet files)

def short(steps, every=None):
    """Overrides for a fit of `steps` steps, scored every `every` (default: once, at the end)."""
    return [f"sigma_estimator.max_steps={steps}", f"sigma_estimator.eval_every={every or steps}",
            "sigma_estimator.min_steps=0"]


SMALL = ["slug=test", "data.n=2000", "data.dim=16", "model.dim=16",
         "corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 1.0}]}"]


MAIN_RUN_IDS = {  # slug=test; changed deliberately by the corruption pipeline and the noise-robust rename
    "configs/noise_robust_imf.yaml": "noise_robust_imf-s42-df00404d", "configs/imagenet.yaml": "imf-s42-f3a3d75c",
    "configs/imf.yaml": "imf-s42-84122166", "configs/mnist.yaml": "imf-s42-f1f00261",
    "configs/fmd.yaml": "noise_robust_imf-s42-fa67dde9", "configs/cifar10_imf.yaml": "noise_robust_imf-s42-c350a6f9",
    "configs/hagen.yaml": "noise_robust_mf-s42-efc2ece5", "configs/cifar10.yaml": "noise_robust_mf-s42-c1ad01be"}

BEFORE_RENAME = {"configs/noise_robust_imf.yaml": "ambient_imf-s42-1ad94d6b", "configs/fmd.yaml": "ambient_imf-s42-751226d4"}


def test_every_config_keeps_mains_run_id():
    assert sorted(glob.glob("configs/*.yaml")) == sorted(MAIN_RUN_IDS)
    for config, run_id in MAIN_RUN_IDS.items():
        assert load(config, ["slug=test"]).run_id == run_id, config


def test_renamed_configs_differ_only_in_the_objective_name():
    """With the old objective name they give the run ids they had before the rename (2026-12-06)."""
    for config, run_id in BEFORE_RENAME.items():
        assert load(config, ["slug=test", "objective.name=ambient_imf"]).run_id == run_id, config


def test_estimator_settings_stay_out_of_the_run_id():
    cfg = load("configs/noise_robust_imf.yaml", SMALL)
    assert cfg.run_id == replace(cfg, sigma_estimator=None).run_id
    assert cfg.run_id == replace(cfg, sigma_estimator={**cfg.sigma_estimator, "max_steps": 1}).run_id


@pytest.mark.parametrize("name,shape", [("mlp", (16,)), ("cnn", (1, 32, 32)), ("cnn", (4, 32, 32))])
@pytest.mark.parametrize("uncertainty", [False, True])
def test_estimators_map_inputs_to_log_sigma(name, shape, uncertainty):
    g = ESTIMATORS[name](shape, uncertainty)
    assert g(torch.randn(5, *shape)).shape == (5, 2 if uncertainty else 1)


def fit_and_label(cfg):
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg)
    noisy = data.sigma > 0
    g, val, n_fit, n_hold = fit(data, torch.nonzero(~noisy).squeeze(1), cfg, "cpu")
    mu, s = predict(g, data, torch.arange(len(data)), cfg.sigma_estimator, "cpu")
    labels = label(mu, s, noisy)
    assert n_fit + n_hold == int((~noisy).sum()) and torch.equal(labels["sigma_hat"] > 0, noisy)
    return val, labels


def test_default_prior_draws_the_objectives_times():
    cfg = load("configs/noise_robust_imf.yaml", SMALL)
    o = cfg.objective
    torch.manual_seed(0)
    sigma = PRIORS[cfg.sigma_estimator["prior"]](1000, cfg, None, "cpu")
    torch.manual_seed(0)
    t = sample_tr(1000, o["P_mean"], o["P_std"], o["data_proportion"], "cpu")[0]
    assert cfg.sigma_estimator["prior"] == "flow_schedule" and torch.equal(sigma, noise_level(t))


@pytest.mark.parametrize("prior", sorted(PRIORS))
@pytest.mark.parametrize("uncertainty", [False, True])
def test_fit_and_label(prior, uncertainty):
    val, labels = fit_and_label(load("configs/noise_robust_imf.yaml", SMALL + short(20) + [
        "sigma_estimator.batch=64", f"sigma_estimator.prior={prior}",
        f"sigma_estimator.uncertainty={uncertainty}"]))
    assert ("covered" in val) == uncertainty and ("s" in labels) == uncertainty


@pytest.mark.parametrize("config", ["configs/mnist.yaml", "configs/imagenet.yaml"])
def test_short_cnn_fit_on_images(data_root, config):  # noqa: F811
    """ImageNet's latents carry a posterior: the estimator trains and labels on fresh draws."""
    fit_and_label(load(config, ["slug=test", SMALL[-1], *short(3), "sigma_estimator.batch=8",
                                "sigma_estimator.eval_batch=16"]))


def test_build_dataset_reads_sigma_hat_before_dropping_noisy(tmp_path):
    cfg = load("configs/noise_robust_imf.yaml", SMALL)
    data = build_dataset(cfg)
    sigma_hat = torch.where(data.sigma > 0, torch.full_like(data.sigma, 0.3), data.sigma)
    torch.save({"sigma_hat": sigma_hat, "fingerprint": fingerprint(cfg)}, tmp_path / "labels.pt")
    with_hat = replace(cfg, data={**cfg.data, "sigma_hat": str(tmp_path / "labels.pt")})
    assert torch.equal(build_dataset(with_hat).sigma, sigma_hat)
    assert torch.equal(build_dataset(with_hat).x, data.x)
    clean_only = replace(with_hat, data={**with_hat.data, "keep_noisy": False})
    assert len(build_dataset(clean_only)) == int((data.sigma == 0).sum())
    torch.save({"sigma_hat": sigma_hat[:-1], "fingerprint": fingerprint(cfg)}, tmp_path / "short.pt")
    with pytest.raises(ValueError):
        build_dataset(replace(cfg, data={**cfg.data, "sigma_hat": str(tmp_path / "short.pt")}))


def test_labels_from_another_corruption_are_rejected(tmp_path):
    """Same seed and split sizes, other var_max: the fingerprint must catch it."""
    cfg = load("configs/noise_robust_imf.yaml", SMALL)
    other = load("configs/noise_robust_imf.yaml", SMALL[:-1] + [
        "corruption={clean_frac: 0.5, ops: [{name: additive, noise: gaussian, var_max: 0.5}]}"])
    data = build_dataset(other)
    torch.save({"sigma_hat": data.sigma, "fingerprint": fingerprint(other)}, tmp_path / "other.pt")
    assert torch.equal(data.sigma > 0, build_dataset(cfg).sigma > 0)  # only the fingerprint differs
    with pytest.raises(ValueError, match="does not label this training set"):
        build_dataset(replace(cfg, data={**cfg.data, "sigma_hat": str(tmp_path / "other.pt")}))
    torch.save({"sigma_hat": data.sigma}, tmp_path / "unmarked.pt")
    with pytest.raises(ValueError):
        build_dataset(replace(cfg, data={**cfg.data, "sigma_hat": str(tmp_path / "unmarked.pt")}))


def test_estimate_sigma_needs_a_sigma_estimator_section(tmp_path):
    out = subprocess.run([sys.executable, "-m", "scripts.estimate_sigma", str(tmp_path / "x.pt"),
                          "--config", "configs/imf.yaml", "slug=test"], capture_output=True, text=True)
    assert out.returncode != 0 and "no sigma_estimator section" in out.stderr


def test_likelihood_stays_finite_when_s_is_pushed_to_zero():
    g = torch.nn.Linear(4, 2)
    with torch.no_grad():  # s at its floor S_MIN, error log 10
        g.weight.zero_()
        g.bias.copy_(torch.tensor([0.0, -1e4]))
    assert torch.isfinite(loss(g, torch.randn(8, 4), torch.full((8,), 10.0)))
    assert torch.allclose(predict(g, Batch(x=torch.randn(8, 4), sigma=torch.zeros(8)), torch.arange(8),
                                  {"eval_batch": 8}, "cpu")[1], torch.full((8,), S_MIN))


def test_labels_come_from_the_ema_weights():
    """With decay 1 the EMA never moves, so the returned network is g at initialization."""
    cfg = load("configs/noise_robust_imf.yaml", SMALL + short(5) + ["sigma_estimator.batch=64",
                                                    "sigma_estimator.ema=1.0"])
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg)
    noisy = data.sigma > 0
    init = ESTIMATORS["mlp"]((16,), False).state_dict()
    torch.manual_seed(cfg.seed)
    g = fit(data, torch.nonzero(~noisy).squeeze(1), cfg, "cpu")[0]
    assert all(torch.equal(v, g.state_dict()[k]) for k, v in init.items())


def fit_small(*overrides):
    cfg = load("configs/noise_robust_imf.yaml", SMALL + ["sigma_estimator.batch=64", *overrides])
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg)
    return fit(data, torch.nonzero(data.sigma == 0).squeeze(1), cfg, "cpu")[1]


def test_validation_is_fixed_and_leaves_the_rng_alone():
    cfg = load("configs/noise_robust_imf.yaml", SMALL)
    data = build_dataset(cfg)
    g, hold = ESTIMATORS["mlp"]((16,), True), torch.arange(100)
    state = torch.get_rng_state()
    first = validate(g, data, hold, cfg, "cpu")
    assert torch.equal(torch.get_rng_state(), state) and validate(g, data, hold, cfg, "cpu") == first


def test_stops_on_a_plateau():
    """lr 0: the error never improves, so it stops `patience` evaluations after the first, once past min_steps."""
    val = fit_small("sigma_estimator.lr=0.0", "sigma_estimator.max_steps=100", "sigma_estimator.eval_every=2",
                    "sigma_estimator.patience=3", "sigma_estimator.min_steps=4")
    assert val["stop_step"] == 8 and not val["hit_max"] and len(set(val["evals"])) == 1


def test_hits_max_steps_when_it_never_converges():
    val = fit_small("sigma_estimator.max_steps=6", "sigma_estimator.eval_every=2", "sigma_estimator.patience=1000")
    assert val["stop_step"] == 6 and val["hit_max"] and len(val["evals"]) == 3


def test_keeps_the_best_weights():
    val = fit_small("sigma_estimator.lr=0.05", "sigma_estimator.ema=0.0", "sigma_estimator.max_steps=20",
                    "sigma_estimator.eval_every=2", "sigma_estimator.patience=1000")
    assert val["rms_log_err"] == min(val["evals"]) and len(set(val["evals"])) > 1


def test_the_flow_schedule_prior_follows_meanflows_sampler():
    """For a MeanFlow objective the prior draws t as its v0 sampler does (same RNG draws), sigma = t / (1 - t)."""
    cfg = load("configs/cifar10.yaml", ["slug=test"])
    o = cfg.objective
    torch.manual_seed(0)
    got = flow_schedule(1000, cfg, None, "cpu")
    torch.manual_seed(0)
    t = sample_tr_v0(1000, o["P_mean_t"], o["P_std_t"], o["P_mean_r"], o["P_std_r"], o["ratio"], "cpu")[0]
    assert torch.equal(got, noise_level(t))
