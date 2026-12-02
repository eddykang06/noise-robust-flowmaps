from dataclasses import replace

import pytest
import torch

from src.config import load
from src.sigma_estimator import fit, label
from src.training import build_dataset

SMALL = ["slug=test", "data.n=2000", "data.dim=16", "model.dim=16",
         "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}"]


def test_estimator_settings_stay_out_of_the_run_id():
    cfg = load("configs/ambient_imf.yaml", SMALL)
    assert cfg.run_id == replace(cfg, sigma_estimator=None).run_id
    assert cfg.run_id == replace(cfg, sigma_estimator={**cfg.sigma_estimator, "steps": 1}).run_id


@pytest.mark.parametrize("uncertainty", [False, True])
def test_fit_and_label(uncertainty):
    cfg = load("configs/ambient_imf.yaml", SMALL + ["sigma_estimator.steps=20", "sigma_estimator.batch=64",
                                                    f"sigma_estimator.uncertainty={uncertainty}"])
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg)
    noisy = data.sigma > 0
    g, held, n_fit, n_hold = fit(data.x[~noisy], cfg.sigma_estimator, cfg.seed)
    labels = label(g, data.x, noisy)
    assert n_fit + n_hold == int((~noisy).sum()) and ("covered" in held) == uncertainty
    assert torch.equal(labels["sigma_hat"] > 0, noisy) and ("s" in labels) == uncertainty


def test_build_dataset_reads_sigma_hat_before_dropping_noisy(tmp_path):
    cfg = load("configs/ambient_imf.yaml", SMALL)
    data = build_dataset(cfg)
    sigma_hat = torch.where(data.sigma > 0, torch.full_like(data.sigma, 0.3), data.sigma)
    torch.save({"sigma_hat": sigma_hat}, tmp_path / "labels.pt")
    with_hat = replace(cfg, data={**cfg.data, "sigma_hat": str(tmp_path / "labels.pt")})
    assert torch.equal(build_dataset(with_hat).sigma, sigma_hat)
    assert torch.equal(build_dataset(with_hat).x, data.x)
    clean_only = replace(with_hat, data={**with_hat.data, "keep_noisy": False})
    assert len(build_dataset(clean_only)) == int((data.sigma == 0).sum())
    torch.save({"sigma_hat": sigma_hat[:-1]}, tmp_path / "short.pt")
    with pytest.raises(ValueError):
        build_dataset(replace(cfg, data={**cfg.data, "sigma_hat": str(tmp_path / "short.pt")}))
