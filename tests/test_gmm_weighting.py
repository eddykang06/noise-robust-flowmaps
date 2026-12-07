"""The two-mode GMM with an exact flow map (nrfm.datasets.gmm) and the inverse-variance weight option of the
noise-robust objective (off by default)."""

import json

import pytest
import torch

from nrfm.config import kwargs, load
from nrfm.datasets import gmm
from nrfm.models import MODELS
from nrfm.objectives import OBJECTIVES, noise_robust_imf
from nrfm.training import build_dataset, evaluate, reference, train

CONFIG = "configs/gmm.yaml"


def test_velocity_limits():
    x = torch.randn(64, 2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(gmm.velocity(x, torch.zeros(64)), -x.double(), atol=1e-12)   # x_0 = x0: E[eps - x0] = -x
    assert torch.allclose(gmm.velocity(x, torch.ones(64)), x.double(), atol=1e-12)     # x_1 = eps: E[eps - x0] = x


def test_the_exact_flow_carries_noise_to_the_mixture():
    eps = torch.randn(8000, 2, generator=torch.Generator().manual_seed(1))
    x = gmm.flow(eps, torch.ones(8000), torch.zeros(8000))
    right = x[:, 0] > 0
    assert abs(right.float().mean() - 0.5) < 0.03
    for side, mu in ((right, 1.0), (~right, -1.0)):
        assert abs(x[side, 0].mean() - mu) < 0.02 and abs(x[side].std(0).mean() - gmm.S) < 0.02


def test_the_flow_map_is_a_semigroup():
    gen = torch.Generator().manual_seed(2)
    x, t = torch.randn(256, 2, generator=gen), 0.2 + 0.8 * torch.rand(256, generator=gen)
    s, r = 0.6 * t, 0.2 * t
    direct = gmm.flow(x, t, r)
    assert torch.allclose(gmm.flow(gmm.flow(x, t, s), s, r), direct, atol=1e-8)


def test_exact_scores_are_added_to_the_evaluation():
    cfg = load(CONFIG, ["slug=test", "metric.n_samples=256"])
    torch.manual_seed(0)
    net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    out = evaluate(net, cfg, reference(cfg))
    assert {"map_mse@1", "map_mse@2", "u_mse", "wasserstein2@1"} <= set(out)
    assert all(torch.isfinite(torch.tensor(v)) for k, v in out.items() if k.startswith(("map", "u_")))
    assert sum(k.startswith("u_mse_t[") for k in out) == len(gmm.SIGMA_EDGES) + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_training_records_the_exact_scores_with_inverse_variance_weighting(tmp_path):
    cfg = load(CONFIG, ["slug=test", f"out_root={tmp_path}", f"runs_dir={tmp_path}", "objective.weighting=inverse_variance",
                        "data.n=4096", "metric.n_samples=256", "train.steps=200", "train.eval_every=100"])
    train(cfg)
    records = [json.loads(l) for l in (tmp_path / "test.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [100, 200]
    assert all({"map_mse@1", "map_mse@2", "u_mse", "wasserstein2@1"} <= set(r["metrics"]) for r in records)


def test_the_option_is_off_by_default_and_refused_with_the_adaptive_weight():
    cfg = load(CONFIG, ["slug=test", "data.n=512"])
    assert "weighting" not in cfg.objective
    batch = build_dataset(cfg)
    out = []
    for extra in ({}, {"weighting": "none"}):
        torch.manual_seed(0)
        net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
        torch.manual_seed(1)
        out.append(OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective), **extra)[0])
    assert torch.equal(*out)
    with pytest.raises(ValueError, match="norm_p"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "norm_p": 1.0, "weighting": "inverse_variance"})
    with pytest.raises(ValueError, match="none or inverse_variance"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "weighting": "adaptive"})
