"""CIFAR-10 on noise-robust iMF (configs/cifar10.yaml): seeded and per-sample-level noise, Laplace and
uniform noise, fixed splits, the config and every setting of configs/cifar10/README.md as overrides of it
(on synthetic CIFAR-10 files), a CPU training step with a tiny DiT, the objective's opt-in for blur, and
the Omni classifier."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from src import corrupt as corrupt_module
from src.config import kwargs, load
from src.corrupt import QUANTILES, corrupt, save_split
from src.data import Batch
from src.datasets import cifar10
from src.models import imfDiT
from src.objectives import OBJECTIVES
from src.omni_classifier import Classifier, annotate_levels, grid, pools, summary, to_sigma
from src.training import build_dataset

CONFIG = "configs/cifar10.yaml"


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    corrupt_module.load_levels.cache_clear()
    yield tmp_path
    corrupt_module.load_levels.cache_clear()


@pytest.fixture
def cifar_files(data_root):
    """100 training images (10 per class), 20 test images, and the class-stratified 10% split."""
    rng = np.random.default_rng(0)
    (data_root / "cifar10").mkdir()
    for split, n in [("train", 100), ("test", 20)]:
        np.savez(data_root / "cifar10" / f"{split}.npz", images=rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8),
                 labels=np.arange(n) % 10)
    save_split(data_root / "cifar10/splits/clean0.10-seed42.json", torch.arange(100) % 10, 0.1, seed=42)
    cifar10.load.cache_clear()
    yield data_root
    cifar10.load.cache_clear()


def images(n, gen):
    return Batch(x=torch.rand(n, 3, 8, 8, generator=gen) * 2 - 1, sigma=torch.zeros(n), cond=torch.arange(n) % 10)


def settings() -> dict:
    """configs/cifar10/README.md's settings table: setting -> its overrides."""
    text = Path("configs/cifar10/README.md").read_text().split("## Settings")[1].split("\n## ")[0]
    rows = [line.split(" | ", 1) for line in text.splitlines() if line.startswith("| ") and not line.startswith("| setting")]
    return {name[2:]: re.findall(r"`([^`]+)`", rest) for name, rest in rows}


# --- noise ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("noise,kurtosis", [("gaussian", 0.0), ("uniform", -1.2), ("laplace", 3.0)])
def test_noise_has_the_stated_std_and_shape(gen, noise, kurtosis):
    for seed in (None, 7):
        clean = Batch(x=torch.zeros(400, 3, 16, 16), sigma=torch.zeros(400))
        spec = {"clean_frac": 0.0, "ops": [{"name": "additive", "noise": noise, "sigma": 0.5,
                                            **({} if seed is None else {"seed": seed})}]}
        z = corrupt(clean, spec, gen(0)).x.double().flatten()
        assert abs(z.std() - 0.5) < 0.005 and abs(z.mean()) < 0.003
        assert abs(((z / z.std()) ** 4).mean() - 3 - kurtosis) < 0.1, noise
        if noise == "uniform":
            assert z.abs().max() <= 0.5 * 3 ** 0.5 + 1e-6


def test_quantiles_are_finite_and_unit_variance():
    u = torch.cat([torch.tensor([corrupt_module.U_MIN, 0.5, 1 - 2 ** -53], dtype=torch.float64), torch.rand(1_000_000, dtype=torch.float64)])
    for noise, q in QUANTILES.items():
        z = q(u)
        assert torch.isfinite(z).all() and abs(z[3:].var() - 1) < 0.01, noise


def test_seeded_noise_depends_on_the_sample_only(gen):
    """Sample i's draw is the same whatever the split, a preceding op, the level or the distribution's
    monotone map: Gaussian, uniform and Laplace noise of one seed share their uniforms."""
    clean = images(64, gen(0))
    op = lambda **kw: {"name": "additive", "seed": 3, **kw}
    a = corrupt(clean, {"clean_frac": 0.5, "ops": [op(noise="gaussian", sigma=0.5)]}, gen(1))
    b = corrupt(clean, {"clean_frac": 0.0, "ops": [op(noise="gaussian", sigma=0.25)]}, gen(2))
    both = a.sigma > 0
    assert torch.allclose((a.x - clean.x)[both] / 0.5, (b.x - clean.x)[both] / 0.25, atol=1e-5)
    blurred = corrupt(clean, {"clean_frac": 0.0, "ops": [{"name": "blur", "sigma_px": 0.8}, op(noise="gaussian", sigma=0.25)]}, gen(3))
    only_blur = corrupt(clean, {"clean_frac": 0.0, "ops": [{"name": "blur", "sigma_px": 0.8}]}, gen(4))
    assert torch.allclose(blurred.x - only_blur.x, b.x - clean.x, atol=1e-5)
    zeros = Batch(x=torch.zeros(64, 3, 8, 8), sigma=torch.zeros(64))
    g, l, u = (corrupt(zeros, {"clean_frac": 0.0, "ops": [op(noise=noise, sigma=1.0)]}, gen(5)).x.flatten()
               for noise in ("gaussian", "laplace", "uniform"))
    for other in (l, u):  # one monotone map of the other: sorted by the Gaussian draw, never decreasing
        assert (other[g.argsort()].diff() >= -1e-6).all()


# --- split and levels ----------------------------------------------------------------------------

def test_split_is_class_stratified_and_fixes_the_corrupted_samples(data_root, gen):
    labels = torch.arange(1000) % 10
    save_split(data_root / "s.json", labels, 0.1, seed=42)
    split = json.loads((data_root / "s.json").read_text())
    clean = torch.tensor(split["clean"])
    assert len(clean) == 100 and torch.equal(torch.bincount(labels[clean]), torch.full((10,), 10))
    data = images(1000, gen(0))
    spec = {"clean_frac": 0.1, "split": "s.json", "ops": [{"name": "additive", "noise": "gaussian", "sigma": 0.5}]}
    a, b = corrupt(data, spec, gen(1)), corrupt(data, spec, gen(2))
    assert torch.equal(torch.nonzero(a.sigma == 0).squeeze(1), clean) and torch.equal(a.sigma, b.sigma)
    with pytest.raises(ValueError, match="keeps 0.1 clean"):
        corrupt(data, {**spec, "clean_frac": 0.2}, gen(1))
    with pytest.raises(ValueError, match="not a split"):
        corrupt(images(999, gen(0)), spec, gen(1))


def test_levels_give_each_sample_its_sigma(data_root, gen):
    n = 50
    noisy = torch.arange(n) % 5 != 0
    sigma = torch.where(noisy, torch.linspace(0.1, 3.0, n), 0.0).double()
    torch.save({"sigma": sigma, "noisy": noisy}, data_root / "levels.pt")
    (data_root / "s.json").write_text(json.dumps({"clean_frac": 0.2, "clean": torch.nonzero(~noisy).squeeze(1).tolist(),
                                                  "noisy": torch.nonzero(noisy).squeeze(1).tolist()}))
    spec = {"clean_frac": 0.2, "split": "s.json", "ops": [{"name": "additive", "noise": "gaussian", "levels": "levels.pt", "seed": 1}]}
    obs = corrupt(images(n, gen(0)), spec, gen(1))
    assert torch.allclose(obs.sigma, sigma.float())
    with pytest.raises(ValueError, match="no level"):
        corrupt(images(n, gen(0)), {"clean_frac": 0.0, "ops": spec["ops"]}, gen(1))
    with pytest.raises(ValueError, match="exactly one"):
        corrupt(images(n, gen(0)), {"clean_frac": 0.0, "ops": [{"name": "additive", "noise": "gaussian", "sigma": 1.0, "levels": "levels.pt"}]}, gen(1))


# --- config and settings -------------------------------------------------------------------------

def test_config_is_unconditional_noise_robust_imf_on_pixels():
    cfg = load(CONFIG, ["slug=test"])
    assert cfg.model == {"name": "imfDiT_B_2", "input_size": 32, "in_channels": 3, "num_classes": 0}
    assert cfg.objective["name"] == "noise_robust_imf" and not cfg.objective["guidance"]
    assert cfg.objective["norm_p"] == 0 and cfg.train["precision"] == "tf32"
    assert cfg.sampler["steps"] == cfg.final_eval["steps"] == [1, 2, 4, 8]
    assert (cfg.train["batch_size"], cfg.train["steps"]) == (256, 100000)
    imagenet = load("configs/imagenet.yaml", ["slug=test"])
    shared = ("P_mean", "P_std", "data_proportion", "cfg_beta", "class_dropout_prob", "norm_p", "norm_eps")
    assert all(cfg.objective[k] == imagenet.objective[k] for k in shared)
    assert all(cfg.train[k] == imagenet.train[k] for k in ("lr", "adam_b2", "warmup_steps", "ema", "eval_every"))
    assert cfg.corruption["clean_frac"] == 0.1 and cfg.corruption["split"].endswith("clean0.10-seed42.json")


def test_every_readme_setting_loads_and_builds(cifar_files):
    rows = settings()
    assert len(rows) == 8 and rows["Gaussian, std 0.50"] == []
    for name, overrides in rows.items():
        data = build_dataset(load(CONFIG, ["slug=test", *overrides]))
        corrupted = data.sigma > 0  # nongaussian is None without ops
        if data.nongaussian is not None:
            corrupted |= data.nongaussian
        if name == "all clean":
            assert len(data) == 100 and not corrupted.any(), name
        elif name == "clean 10% only":
            assert len(data) == 10 and not corrupted.any(), name
        else:
            assert corrupted.sum() == 90, name
            assert torch.equal(torch.bincount(data.cond[~corrupted], minlength=10), torch.ones(10, dtype=torch.long)), name
    base = build_dataset(load(CONFIG, ["slug=test"]))
    assert torch.allclose(base.sigma[base.sigma > 0], torch.tensor(0.5))


def test_a_cpu_training_step_with_a_tiny_dit(cifar_files):
    cfg = load(CONFIG, ["slug=test"])
    batch = build_dataset(cfg)[torch.arange(0, 100, 10)]  # one image per class
    assert (batch.sigma > 0).any() and (batch.sigma == 0).any()
    torch.manual_seed(0)
    net = imfDiT.imfDiT(input_size=32, patch_size=4, in_channels=3, hidden_size=64, depth=2, num_heads=4,
                        num_classes=cfg.model["num_classes"], aux_head_depth=1)
    before = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.Adam(net.parameters(), lr=cfg.train["lr"])
    loss, _ = OBJECTIVES[cfg.objective["name"]](net, batch, **kwargs(cfg.objective))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))


# --- objective and classifier --------------------------------------------------------------------

def test_ambient_objective_trains_blurred_samples_only_when_asked():
    cfg = load(CONFIG, ["slug=test"])
    net = None  # both checks raise before the network is called
    batch = Batch(x=torch.zeros(4, 3, 32, 32), sigma=torch.zeros(4), cond=torch.zeros(4, dtype=torch.long),
                  nongaussian=torch.tensor([False, True, False, False]))
    with pytest.raises(ValueError, match="non-Gaussian"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "nongaussian": "refuse"})
    with pytest.raises(ValueError, match="refuse or as_gaussian"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "nongaussian": "maybe"})


def test_classifier_is_the_first_half_of_the_flow_maps_dit_with_one_logit():
    model = load(CONFIG, ["slug=test"]).model
    net = Classifier(model)
    assert len(net.backbone.shared_blocks) == 6 and not hasattr(net.backbone, "u_final_layer")  # B/2: 12 blocks
    assert net(torch.randn(3, 3, 32, 32), torch.rand(3)).shape == (3,)


class Threshold(torch.nn.Module):
    """A fake classifier: clean probability 0.5 once t exceeds the sample's mean pixel."""
    def forward(self, z, t):
        return torch.where(t > self.cut, 0.0, -10.0)


def test_annotation_takes_the_first_crossing_and_flags_samples_that_never_cross():
    net = Threshold()
    ts = grid({"t_step": 0.1, "t_max": 0.5})
    net.cut = torch.tensor(0.25)
    t, crossed, last = annotate_levels(net, torch.zeros(5, 3, 4, 4), ts, 3, 0.45, 2, torch.Generator().manual_seed(0), "cpu")
    assert torch.allclose(t, torch.full((5,), 0.3, dtype=torch.float64)) and crossed.all()
    net.cut = torch.tensor(0.9)
    t, crossed, _ = annotate_levels(net, torch.zeros(5, 3, 4, 4), ts, 3, 0.45, 2, torch.Generator().manual_seed(0), "cpu")
    assert (t == 0.5).all() and not crossed.any()
    s = summary(to_sigma(t), crossed)
    assert s["n_never_crossed"] == 5 and abs(s["mean_sigma"] - 1.0) < 1e-9


def test_pools_split_clean_from_blurred():
    batch = Batch(x=torch.zeros(4, 1), sigma=torch.tensor([0.0, 0.0, 0.5, 0.0]),
                  nongaussian=torch.tensor([False, True, False, False]))
    clean, corrupted = pools(batch)
    assert clean.tolist() == [0, 3] and corrupted.tolist() == [1, 2]
