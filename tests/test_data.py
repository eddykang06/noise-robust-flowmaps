import math
from dataclasses import replace

import pytest
import torch
from torchvision.transforms.functional import gaussian_blur

from nrfm.config import kwargs, load
from nrfm.corrupt import blur, corrupt
from nrfm.data import Batch
from nrfm.datasets import DATASETS
from nrfm.objectives import OBJECTIVES
from nrfm.path import bcast, interpolate
from nrfm.embed import basis, frame
from nrfm.metrics import wasserstein2
from nrfm.datasets.spiral import sample_clean, spiral
from nrfm.training import build_dataset, reference

CORRUPT = ["slug=test", "corruption={clean_frac: 0.1, ops: [{name: additive, noise: gaussian, sigma: 0.3}]}"]


def test_batch_indexes_set_fields_and_keeps_unset_ones():
    b = Batch(x=torch.arange(6.0).view(3, 2), sigma=torch.tensor([0.0, 1.0, 2.0]), cond=torch.arange(3))
    sub = b[torch.tensor([2, 0])]
    assert torch.equal(sub.x, b.x[[2, 0]]) and torch.equal(sub.cond, torch.tensor([2, 0]))
    assert sub.mask is None and len(sub) == 2


def test_spiral_has_unit_variance(gen):
    var = spiral(200_000, gen(0))[0].var(0)
    assert torch.allclose(var, torch.ones(2), atol=0.1), var


def test_dataset_is_fixed_by_seed_and_distinct_from_reference():
    cfg = load("configs/imf.yaml", CORRUPT)
    d = build_dataset(cfg)
    assert torch.equal(d.x, build_dataset(cfg).x)
    assert not torch.equal(d.x, build_dataset(replace(cfg, seed=43)).x)
    assert not torch.equal(reference(cfg).x[:100], d.x[:100])


def test_clean_only_keeps_exactly_the_clean_samples():
    cfg = load("configs/imf.yaml", CORRUPT)
    d = build_dataset(cfg)
    clean = build_dataset(replace(cfg, data={**cfg.data, "keep_noisy": False}))
    assert torch.equal(clean.x, d.x[d.sigma == 0]) and (clean.sigma == 0).all()


def additive(clean_frac, **op):
    return {"clean_frac": clean_frac, "ops": [{"name": "additive", **op}]}


@pytest.mark.parametrize("noise", ["gaussian", "uniform"])
def test_fixed_sigma_additive(gen, noise):
    clean = sample_clean(200_000, gen(1))
    obs = corrupt(clean, additive(0.1, noise=noise, sigma=0.3), gen(2))
    noisy = obs.sigma > 0
    z = (obs.x - clean.x)[noisy]
    assert abs(noisy.float().mean() - 0.9) < 0.005
    assert abs(z.std() - 0.3) < 0.003 and abs(z.mean()) < 0.003
    assert torch.equal(obs.sigma.unique(), torch.tensor([0.0, 0.3]))
    assert torch.equal(obs.x[~noisy], clean.x[~noisy]) and not obs.nongaussian.any()
    if noise == "uniform":
        assert z.abs().max() <= 0.3 * 3 ** 0.5 + 1e-5


@pytest.mark.parametrize("noise", ["gaussian", "uniform"])
def test_per_sample_variance_additive(gen, noise):
    clean = sample_clean(200_000, gen(1))
    obs = corrupt(clean, additive(1 / 3, noise=noise, var_max=10.0), gen(2))
    noisy = obs.sigma > 0
    var = obs.sigma[noisy] ** 2
    assert abs(noisy.float().mean() - 2 / 3) < 0.005
    assert var.max() <= 10.0 and abs(var.mean() - 5.0) < 0.05 and abs(var.std() - 10 / 12 ** 0.5) < 0.05
    z = (obs.x - clean.x)[noisy] / obs.sigma[noisy, None]
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1.0) < 0.01
    assert torch.equal(obs.x[~noisy], clean.x[~noisy])
    if noise == "uniform":
        assert z.abs().max() <= 3 ** 0.5 + 1e-5


def test_additive_gaussian_is_the_forward_process(gen):
    """y = x + sigma e rescaled by 1 / (1 + sigma) is the path (1 - t) x + t e at t = sigma / (1 + sigma),
    with the same e: corrupting zeros with the same generator gives sigma e."""
    x = sample_clean(4096, gen(1)).x
    spec = additive(0.0, noise="gaussian", var_max=1.0)
    zero = corrupt(Batch(x=torch.zeros_like(x), sigma=torch.zeros(len(x))), spec, gen(2))
    obs = corrupt(Batch(x=x, sigma=torch.zeros(len(x))), spec, gen(2))
    t = obs.sigma / (1 + obs.sigma)
    assert torch.equal(obs.sigma, zero.sigma) and (obs.sigma > 0).all()
    assert torch.allclose(obs.x / bcast(1 + obs.sigma, x), interpolate(x, zero.x / bcast(obs.sigma, x), t), atol=1e-5)


def test_levels_are_reproducible_from_the_seed(gen):
    clean = sample_clean(10_000, gen(1))
    spec = additive(0.5, noise="gaussian", var_max=1.0)
    a, b, c = corrupt(clean, spec, gen(2)), corrupt(clean, spec, gen(2)), corrupt(clean, spec, gen(3))
    assert torch.equal(a.x, b.x) and torch.equal(a.sigma, b.sigma) and not torch.equal(a.sigma, c.sigma)


def test_ops_compose_in_order_and_sigma_adds_in_quadrature(gen):
    clean = Batch(x=torch.zeros(50_000, 4), sigma=torch.zeros(50_000))
    spec = {"clean_frac": 0.0, "ops": [{"name": "additive", "noise": "gaussian", "sigma": 0.3},
                                       {"name": "additive", "noise": "gaussian", "sigma": 0.4}]}
    obs = corrupt(clean, spec, gen(0))
    assert torch.allclose(obs.sigma, torch.full((50_000,), 0.5)) and abs(obs.x.std() - 0.5) < 0.005


@pytest.mark.parametrize("sigma_px", [1.3, [0.5, 2.0]])
def test_blur_matches_torchvision_and_is_flagged(gen, sigma_px):
    x = torch.rand(6, 3, 16, 20, generator=gen(0))
    out = blur(Batch(x=x, sigma=torch.zeros(6)), gen(1), sigma_px=sigma_px)
    lo, hi = (sigma_px, sigma_px) if isinstance(sigma_px, float) else sigma_px
    s = lo + (hi - lo) * torch.rand(6, generator=gen(1))               # the draws blur makes
    k = 2 * math.ceil(3 * hi) + 1
    for i in range(6):
        assert torch.allclose(out.x[i], gaussian_blur(x[i:i + 1], [k, k], [s[i].item()] * 2)[0], atol=1e-6)
    assert out.nongaussian.all() and (out.sigma == 0).all()


def test_blur_needs_images(gen):
    with pytest.raises(ValueError, match="images"):
        blur(Batch(x=torch.zeros(4, 16), sigma=torch.zeros(4)), gen(0), sigma_px=1.0)


def test_blur_refuses_data_that_are_not_pixels(gen):
    latents = Batch(x=torch.zeros(4, 4, 8, 8), sigma=torch.zeros(4))
    spec = {"clean_frac": 0.0, "ops": [{"name": "blur", "sigma_px": 1.0}]}
    with pytest.raises(ValueError, match="pixel-space"):
        corrupt(latents, spec, gen(0), pixels=False)
    assert corrupt(latents, spec, gen(0), pixels=True).nongaussian.all()
    assert (DATASETS["mnist"].PIXELS, DATASETS["fmd"].PIXELS, DATASETS["imagenet"].PIXELS) == (True, True, False)


def test_noise_robust_objective_rejects_non_gaussian_samples():
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test"])
    batch = Batch(x=torch.zeros(4, 64), sigma=torch.zeros(4), nongaussian=torch.tensor([False, True, False, False]))
    with pytest.raises(ValueError, match="non-Gaussian"):
        OBJECTIVES["noise_robust_imf"](None, batch, **kwargs(cfg.objective))


def test_data_with_its_own_noise_takes_no_ops(gen):
    real = Batch(x=torch.zeros(10, 4), sigma=torch.full((10,), 0.2))
    assert corrupt(real, {"clean_frac": 1.0, "ops": []}, gen(0)) is real
    with pytest.raises(ValueError, match="noise is in the data"):
        corrupt(real, additive(0.5, noise="gaussian", sigma=0.1), gen(0))


def test_tf32_is_off():
    import nrfm.data  # noqa: F401  sets the flags on import
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32


def test_wasserstein2(gen):
    p, q = torch.randn(1000, 2, generator=gen(4)), torch.randn(1000, 2, generator=gen(5))
    assert wasserstein2(p, p) < 1e-6
    assert abs(wasserstein2(p, q) - wasserstein2(q, p)) < 1e-9
    # A translation is optimally coupled by itself, so W2 is its length.
    assert abs(wasserstein2(p, p + torch.tensor([3.0, 4.0])) - 5.0) < 1e-5
    # In one dimension the optimal plan matches sorted samples.
    a, b = p[:, :1].double(), q[:, :1].double()
    sorted_w2 = (a.sort(0).values - b.sort(0).values).square().mean().sqrt().item()
    assert abs(wasserstein2(a, b) - sorted_w2) < 1e-9


def test_full_wasserstein2_splits_into_plane_and_off_plane(gen):
    """Against data on the plane, the off-plane cost of a pair does not depend on the
    matching, so W2 in D dimensions is sqrt(W2 in the plane^2 + mean squared distance off it)."""
    dim, n = 8, 256
    ref = torch.cat([sample_clean(n, gen(0)).x, torch.zeros(n, dim - 2)], 1)
    x = torch.randn(n, dim, generator=gen(1))
    full = wasserstein2(x @ basis(dim).T, ref @ basis(dim).T)
    split = (wasserstein2(x[:, :2], ref[:, :2]) ** 2 + x[:, 2:].square().sum(1).mean().item()) ** 0.5
    assert abs(full - split) < 1e-4


@pytest.mark.parametrize("dim", [2, 8, 512])
def test_basis_is_fixed_and_orthogonal(dim):
    q = basis(dim)
    assert torch.equal(q, basis(dim))
    assert torch.allclose(q.T @ q, torch.eye(dim), atol=1e-5)


def test_embedded_dataset_lies_on_the_plane_and_noise_keeps_its_shape():
    """Clean samples are the 2-D toy in the plane, with nothing off it; uniform noise is added in
    the observed coordinates (the shared corruption step), so it stays inside its box there."""
    var = ["data.dim=16", "model.dim=16"]
    clean = build_dataset(load("configs/imf.yaml", ["slug=test", *var]))
    gen = torch.Generator().manual_seed(42)
    assert torch.allclose(frame(clean.x)[:, :2], sample_clean(len(clean), gen).x, atol=1e-5)
    assert frame(clean.x)[:, 2:].abs().max() < 1e-5

    box = ["corruption={clean_frac: 0.3333, ops: [{name: additive, noise: uniform, var_max: 1.0}]}"]
    obs = build_dataset(load("configs/imf.yaml", ["slug=test", *var, *box]))
    noise = (obs.x - clean.x)[obs.sigma > 0] / obs.sigma[obs.sigma > 0, None]
    assert noise.abs().max() <= 3 ** 0.5 + 1e-3
    assert abs(noise.std() - 1.0) < 0.02


def test_resample_draws_from_the_posterior_and_is_a_no_op_without_one():
    batch = Batch(x=torch.randn(64, 4), sigma=torch.zeros(64))
    state = torch.random.get_rng_state()
    assert batch.resample() is batch and torch.equal(torch.random.get_rng_state(), state)  # no randomness used

    batch = replace(batch, x_std=torch.rand(64, 4))
    torch.manual_seed(0)
    drawn = batch.resample()
    torch.manual_seed(0)
    assert torch.equal(drawn.x, batch.x + batch.x_std * torch.randn(64, 4)) and drawn.x_std is None

    many = Batch(x=torch.full((200_000, 2), 3.0), sigma=torch.zeros(200_000), x_std=torch.tensor([0.5, 2.0]).expand(200_000, 2))
    draws = many.resample().x
    assert torch.allclose(draws.mean(0), torch.tensor([3.0, 3.0]), atol=0.02)
    assert torch.allclose(draws.std(0), torch.tensor([0.5, 2.0]), rtol=0.01)


def test_corruption_keeps_the_posterior_and_labels(gen):
    batch = Batch(x=torch.zeros(1000, 4), sigma=torch.zeros(1000), cond=torch.arange(1000), x_std=torch.rand(1000, 4))
    out = corrupt(batch, additive(0.5, noise="gaussian", sigma=0.5), gen(0))
    assert out.x_std is batch.x_std and out.cond is batch.cond and not torch.equal(out.x, batch.x)
