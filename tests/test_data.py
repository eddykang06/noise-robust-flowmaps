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
from nrfm.sigma_estimator import fingerprint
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


def test_as_clean_drops_the_noisy_samples_level_and_keeps_their_data():
    """`data.as_clean`: the same stored set (same fingerprint, same x), every sigma 0, the noisy samples flagged
    non-Gaussian (so they keep the corrupted samples' augmentation); absent, nothing changes."""
    cfg = load("configs/imf.yaml", CORRUPT)
    d = build_dataset(cfg)
    naive = build_dataset(replace(cfg, data={**cfg.data, "as_clean": True}))
    assert fingerprint(replace(cfg, data={**cfg.data, "as_clean": True})) == fingerprint(cfg)
    assert torch.equal(naive.x, d.x) and (naive.sigma == 0).all() and (d.sigma > 0).any()
    assert torch.equal(naive.nongaussian, d.sigma > 0)
    assert d.nongaussian is None or not d.nongaussian.any()
    assert build_dataset(replace(cfg, data={**cfg.data, "as_clean": False})).sigma.equal(d.sigma)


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


# --- time-first sampling -------------------------------------------------------------------------

T_MARGIN = 0.05
MF_TIMES = dict(P_mean_t=-2.0, P_std_t=2.0, P_mean_r=-2.0, P_std_r=2.0, ratio=0.75)  # MeanFlow's CIFAR-10 sampler


def levels():
    """1,000 images: 10% clean, 80% at sigma 0.5 and 10% at their own level (blur annotations), as a mix."""
    sigma = torch.full((1000,), 0.5)
    sigma[::10] = 0.0
    sigma[5::10] = torch.linspace(0.1, 3.0, 100)
    return sigma


def mf_sampler(sigma, batch_size=128, seed=0):
    from functools import partial

    from nrfm.data import TimeFirstSampler
    from nrfm.objectives.noise_robust_mf import times
    from nrfm.path import time_threshold
    return TimeFirstSampler(time_threshold(sigma, T_MARGIN), batch_size, partial(times, **MF_TIMES), seed)


def test_time_threshold_and_admissible_agree():
    from nrfm.path import admissible, time_threshold
    sigma, t = levels(), torch.rand(1000)
    assert torch.equal(t > time_threshold(sigma, T_MARGIN), admissible(sigma, t, T_MARGIN))
    assert (time_threshold(sigma, T_MARGIN)[sigma == 0] == -torch.inf).all()
    assert torch.allclose(time_threshold(torch.tensor([0.5]), T_MARGIN), torch.tensor([0.5 / 1.5 + T_MARGIN]))


def test_time_first_sampler_fills_every_slot_with_an_admissible_image():
    """Every (image, t) pair the sampler yields is admissible: a clean image, or a noisy one above its level;
    the times are the objective's own draws, t >= r."""
    from nrfm.objectives.noise_robust_mf import sample_tr_v0
    from nrfm.path import admissible
    sigma = levels()
    sampler = mf_sampler(sigma)
    g = torch.Generator().manual_seed(0)
    torch.randint(2 ** 62, (1,), generator=g)  # the first pass's seed
    t_ref, r_ref = sample_tr_v0(128, *MF_TIMES.values(), "cpu", g)
    index, t, r = next(sampler)
    assert torch.equal(t, t_ref) and torch.equal(r, r_ref)  # the time sampler is unchanged
    for _ in range(300):
        assert admissible(sigma[index], t, T_MARGIN).all() and (t >= r).all()
        assert index.dtype == torch.long and index.shape == t.shape == (128,)
        index, t, r = next(sampler)


def test_time_first_sampler_draws_uniformly_among_the_admissible_images():
    """Over time: at a t every image is admissible at, images are uniform over the dataset (the clean
    10% get 10% of the draws); below the sigma-0.5 images' threshold none of them appears; clean images
    are drawn equally often."""
    sigma = levels()
    sampler = mf_sampler(sigma, batch_size=256, seed=1)
    draws = [next(sampler)[:2] for _ in range(1500)]
    index, t = torch.cat([d[0] for d in draws]), torch.cat([d[1] for d in draws])
    high = t > 0.85  # above every threshold but sigma > 3.9: all 1,000 images admissible
    assert abs((sigma[index[high]] == 0).float().mean() - 0.1) < 0.02 and high.sum() > 20_000
    low = t < 0.5 / 1.5 + T_MARGIN
    assert not (sigma[index[low]] == 0.5).any() and low.sum() > 100_000
    counts = torch.bincount(index, minlength=1000).float()
    clean = counts[sigma == 0]
    assert clean.min() > 0.8 * clean.mean() and clean.max() < 1.2 * clean.mean()  # ~2,000 each
    half = counts[sigma == 0.5]
    assert half.min() > 0.5 * half.mean() and half.max() < 1.5 * half.mean()


def test_time_first_sampler_walks_a_shuffled_pass_and_skips_what_is_not_admissible():
    """Within a pass every image comes up once, in a random order; a slot whose t forbids the image at the
    walk's position takes the next admissible one, and the forbidden image waits for the next pass."""
    from nrfm.data import TimeFirstSampler
    sigma = torch.tensor([0.0, 0.5, 0.0, 0.5, 0.5, 0.0])
    low_t = lambda n, g: (torch.full((n,), 0.2), torch.full((n,), 0.1))  # below sigma 0.5's threshold
    sampler = TimeFirstSampler(torch.where(sigma == 0, -torch.inf, 0.4), 3, low_t, seed=0)
    first = torch.randperm(6, generator=torch.Generator().manual_seed(sampler.pass_seed))
    index, _, _ = next(sampler)
    assert index.tolist() == [i for i in first.tolist() if sigma[i] == 0]  # the pass's clean images, in its order
    assert sampler.pos == first.tolist().index(index[-1].item()) + 1  # the walk stops at the last one taken
    seed = sampler.pass_seed
    index, _, _ = next(sampler)  # the pass's remaining noisy images are skipped; a fresh pass gives the same three
    assert sorted(index.tolist()) == [0, 2, 5] and sampler.pass_seed != seed


def test_time_first_sampler_resumes_bitwise_from_its_state(tmp_path):
    sigma = levels()
    a = mf_sampler(sigma, seed=3)
    for _ in range(40):
        next(a)
    torch.save(a.state_dict(), tmp_path / "state.pt")
    expected = [next(a) for _ in range(30)]
    b = mf_sampler(sigma, seed=99)
    b.load_state_dict(torch.load(tmp_path / "state.pt"))
    for e, got in zip(expected, (next(b) for _ in range(30))):
        assert all(torch.equal(x, y) for x, y in zip(e, got))
    assert set(a.state_dict()) == {"gen", "pass_seed", "pos"}


def test_time_first_sampler_refuses_a_time_no_image_admits():
    from nrfm.data import TimeFirstSampler
    tiny = lambda n, g: (torch.full((n,), 0.01), torch.full((n,), 0.01))
    with pytest.raises(ValueError, match="no image is admissible"):
        next(TimeFirstSampler(torch.full((50,), 0.4), 4, tiny, seed=0))
    with pytest.raises(ValueError, match="no images"):
        TimeFirstSampler(torch.zeros(0), 4, tiny, seed=0)


def rejection_sampler(sigma, batch_size=128, seed=0):
    from functools import partial

    from nrfm.data import RejectionSampler
    from nrfm.objectives.noise_robust_mf import times
    from nrfm.path import time_threshold
    return RejectionSampler(time_threshold(sigma, T_MARGIN), batch_size, partial(times, **MF_TIMES), seed)


def test_rejection_sampler_fills_every_slot_with_an_admissible_image():
    """Every (image, t) pair the sampler yields is admissible, t >= r; the first round is the uniform stream's
    draw (image, then the objective's times) and a slot it admits keeps exactly that draw."""
    from nrfm.objectives.noise_robust_mf import sample_tr_v0
    from nrfm.path import admissible
    sigma = levels()
    sampler = rejection_sampler(sigma)
    g = torch.Generator().manual_seed(0)
    idx_ref = torch.randint(1000, (128,), generator=g)
    t_ref, r_ref = sample_tr_v0(128, *MF_TIMES.values(), "cpu", g)
    index, t, r = next(sampler)
    kept = admissible(sigma[idx_ref], t_ref, T_MARGIN)
    assert kept.any() and not kept.all()
    assert torch.equal(index[kept], idx_ref[kept]) and torch.equal(t[kept], t_ref[kept]) and torch.equal(r[kept], r_ref[kept])
    assert not torch.equal(t[~kept], t_ref[~kept])  # the rejected slots were drawn again
    for _ in range(300):
        assert admissible(sigma[index], t, T_MARGIN).all() and (t >= r).all()
        assert index.dtype == torch.long and index.shape == t.shape == (128,)
        index, t, r = next(sampler)


def test_rejection_sampler_follows_the_law_of_the_pairs_the_masked_stream_keeps():
    """Over time the sampler's (image, t, r) match the uniform stream's draws with the inadmissible ones dropped:
    the same share of clean images, of times below the sigma-0.5 threshold, the same mean t, the same share of
    r = t; clean images uniform among themselves, noisy ones too."""
    from nrfm.objectives.noise_robust_mf import sample_tr_v0
    from nrfm.path import admissible
    sigma = levels()
    sampler = rejection_sampler(sigma, batch_size=256, seed=1)
    draws = [next(sampler) for _ in range(1500)]
    index, t, r = (torch.cat([d[i] for d in draws]) for i in range(3))
    g = torch.Generator().manual_seed(5)  # the masked stream: uniform images, the objective's times, keep the admissible
    idx_ref = torch.randint(1000, (600_000,), generator=g)
    t_ref, r_ref = sample_tr_v0(600_000, *MF_TIMES.values(), "cpu", g)
    keep = admissible(sigma[idx_ref], t_ref, T_MARGIN)
    idx_ref, t_ref, r_ref = idx_ref[keep], t_ref[keep], r_ref[keep]
    assert 0.3 < keep.float().mean() < 0.6
    threshold = 0.5 / 1.5 + T_MARGIN
    for ours, ref in [((sigma[index] == 0).float(), (sigma[idx_ref] == 0).float()), ((t < threshold).float(), (t_ref < threshold).float()),
                      (t, t_ref), ((r == t).float(), (r_ref == t_ref).float())]:
        assert abs(ours.mean() - ref.mean()) < 0.01, (ours.mean(), ref.mean())
    assert (sigma[index] == 0).float().mean() > 0.15  # clean images beyond their 10% share, as under masking
    counts = torch.bincount(index, minlength=1000).float()
    clean, half = counts[sigma == 0], counts[sigma == 0.5]
    assert clean.min() > 0.8 * clean.mean() and clean.max() < 1.2 * clean.mean()
    assert half.min() > 0.5 * half.mean() and half.max() < 1.5 * half.mean()


def test_rejection_sampler_keeps_each_slots_place_for_imfs_flow_matching_prefix():
    """iMF's time sampler gives the first `data_proportion` of a batch r = t; a redrawn slot takes the draw at
    its own position, so the prefix stays a prefix in every batch."""
    from functools import partial

    from nrfm.data import RejectionSampler
    from nrfm.objectives.noise_robust_imf import times
    from nrfm.path import time_threshold
    sigma = levels()
    sampler = RejectionSampler(time_threshold(sigma, T_MARGIN), 64, partial(times, P_mean=-0.4, P_std=1.0, data_proportion=0.75), 0)
    for _ in range(100):
        _, t, r = next(sampler)
        assert torch.equal(t[:48], r[:48]) and (t[48:] > r[48:]).any()


def test_rejection_sampler_resumes_bitwise_from_its_state(tmp_path):
    sigma = levels()
    a = rejection_sampler(sigma, seed=3)
    for _ in range(40):
        next(a)
    torch.save(a.state_dict(), tmp_path / "state.pt")
    expected = [next(a) for _ in range(30)]
    b = rejection_sampler(sigma, seed=99)
    b.load_state_dict(torch.load(tmp_path / "state.pt"))
    for e, got in zip(expected, (next(b) for _ in range(30))):
        assert all(torch.equal(x, y) for x, y in zip(e, got))
    assert set(a.state_dict()) == {"gen"}


def test_rejection_sampler_refuses_images_no_draw_admits():
    from nrfm.data import RejectionSampler
    tiny = lambda n, g: (torch.full((n,), 0.01), torch.full((n,), 0.01))
    with pytest.raises(ValueError, match="no admissible"):
        next(RejectionSampler(torch.full((50,), 0.4), 4, tiny, seed=0))
    with pytest.raises(ValueError, match="no images"):
        RejectionSampler(torch.zeros(0), 4, tiny, seed=0)


# --- phantom noisy: the time-matched clean control --------------------------------------------------

def phantom(sigma, batch_size=128, seed=0):
    from nrfm.data import PhantomNoisy
    return PhantomNoisy(rejection_sampler(sigma, batch_size, seed), sigma > 0, seed)


def test_levels_without_pixels_match_the_corruption_and_leave_the_data_clean(gen):
    """`levels` gives exactly the sigma and flags `corrupt` gives (a seeded draw of the noisy samples or a split, fixed
    or per-sample levels, ops in sequence), leaves x the clean data, and refuses blur and unseeded noise."""
    from nrfm.corrupt import levels
    clean = Batch(x=torch.rand(300, 3, 8, 8, generator=gen(0)) * 2 - 1, sigma=torch.zeros(300))
    for spec in ({"clean_frac": 0.1, "ops": [{"name": "additive", "noise": "gaussian", "sigma": 0.5, "seed": 42}]},
                 {"clean_frac": 0.3, "ops": [{"name": "additive", "noise": "laplace", "sigma": 0.2, "seed": 2},
                                             {"name": "additive", "noise": "gaussian", "var_max": 0.5, "seed": 1}]}):
        full, labels = corrupt(clean, spec, gen(3)), levels(clean, spec, gen(3))
        assert torch.equal(labels.sigma, full.sigma) and torch.equal(labels.nongaussian, full.nongaussian)
        assert (full.sigma > 0).any() and (full.sigma == 0).any() and not torch.equal(full.x, clean.x)
        assert torch.equal(labels.x, clean.x)
    with pytest.raises(ValueError, match="needs the pixels"):
        levels(clean, {"clean_frac": 0.1, "ops": [{"name": "blur", "sigma_px": 0.8}]}, gen(0))
    with pytest.raises(ValueError, match="needs seed"):
        levels(clean, {"clean_frac": 0.1, "ops": [{"name": "additive", "noise": "gaussian", "sigma": 0.5}]}, gen(0))


def test_phantom_noisy_keeps_the_wrapped_samplers_times_and_swaps_noisy_images_for_clean_ones():
    """The wrapped sampler is untouched: (t, r) are bitwise the noisy run's, a clean image keeps its own position among
    the clean ones, a noisy image's slot gets a uniformly random clean image, and no slot is a noisy image."""
    sigma = levels()
    clean = torch.nonzero(sigma == 0).squeeze(1)
    ref, ours = rejection_sampler(sigma, seed=4), phantom(sigma, seed=4)
    swapped = []
    for _ in range(600):
        index, t, r = next(ref)
        position, t2, r2 = next(ours)
        assert torch.equal(t, t2) and torch.equal(r, r2)
        assert position.shape == t.shape and position.dtype == torch.long
        assert (position >= 0).all() and (position < len(clean)).all()
        own = sigma[index] == 0
        assert own.any() and (~own).any() and torch.equal(clean[position[own]], index[own])
        swapped.append(position[~own])
    counts = torch.bincount(torch.cat(swapped), minlength=len(clean)).float()
    assert counts.min() > 0.8 * counts.mean() and counts.max() < 1.2 * counts.mean()  # uniform over the clean images


def test_phantom_noisy_resumes_bitwise_from_its_state(tmp_path):
    from nrfm.data import PhantomNoisy
    sigma = levels()
    a = phantom(sigma, seed=3)
    for _ in range(40):
        next(a)
    torch.save(a.state_dict(), tmp_path / "state.pt")
    expected = [next(a) for _ in range(30)]
    b = phantom(sigma, seed=99)
    b.load_state_dict(torch.load(tmp_path / "state.pt"))
    for e, got in zip(expected, (next(b) for _ in range(30))):
        assert all(torch.equal(x, y) for x, y in zip(e, got))
    assert set(a.state_dict()) == {"sampler", "gen"}
    with pytest.raises(ValueError, match="no clean"):
        PhantomNoisy(rejection_sampler(torch.full((10,), 0.5)), torch.ones(10, dtype=torch.bool), 0)


def test_phantom_stream_trains_clean_images_only_at_the_noisy_streams_times():
    """`data.phantom_noisy` with rejection sampling, built as training builds it: the set's levels are the noisy run's
    with x the clean data, the batches carry the noisy run's (t, r) bitwise, every image is one of the clean ones at
    sigma 0; uniform sampling, keep_noisy false and as_clean are refused with it."""
    from nrfm.data import PhantomNoisy
    from nrfm.training import stream
    noisy = "corruption={clean_frac: 0.25, ops: [{name: additive, noise: gaussian, sigma: 0.5, seed: 7}]}"
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test", "data.n=2000", noisy, "train.sampling=rejection"])
    control = replace(cfg, data={**cfg.data, "phantom_noisy": True})
    data, labels = build_dataset(cfg), build_dataset(control)
    clean = DATASETS[cfg.data["name"]].build(cfg, torch.Generator().manual_seed(cfg.seed))
    assert torch.equal(labels.sigma, data.sigma) and (labels.sigma > 0).any() and fingerprint(control) == fingerprint(cfg)
    assert torch.equal(labels.x, clean.x) and not torch.equal(data.x[data.sigma > 0], clean.x[data.sigma > 0])
    ref, _ = stream(cfg, data, 64, rank=0)
    ours, sampler = stream(control, labels, 64, rank=0)
    assert isinstance(sampler, PhantomNoisy)
    clean_rows = clean.x[labels.sigma == 0]
    for _ in range(20):
        a, b = next(ref), next(ours)
        assert torch.equal(a.t, b.t) and torch.equal(a.r, b.r) and (a.sigma > 0).any()
        assert len(b) == 64 and (b.sigma == 0).all() and (b.nongaussian is None or not b.nongaussian.any())
        assert all((clean_rows == xi).all(-1).any() for xi in b.x)
    for bad in ({"keep_noisy": False}, {"as_clean": True}):
        with pytest.raises(ValueError, match="phantom_noisy"):
            build_dataset(replace(control, data={**control.data, **bad}))
    with pytest.raises(ValueError, match="uniform"):
        stream(replace(control, train={k: v for k, v in cfg.train.items() if k != "sampling"}), labels, 64, 0)


def test_rejection_stream_carries_the_times_and_the_training_loop_selects_it():
    """`train.sampling: rejection` builds the stream from the objective's time sampler; the batches carry
    (t, r) and only admissible samples, noisy ones included."""
    from nrfm.data import RejectionSampler
    from nrfm.path import admissible
    from nrfm.training import stream
    noisy = "corruption={clean_frac: 0.25, ops: [{name: additive, noise: gaussian, sigma: 0.5}]}"
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test", "data.n=2000", noisy, "train.sampling=rejection"])
    data = build_dataset(cfg)
    minibatches, sampler = stream(cfg, data, 64, rank=0)
    batch = next(minibatches)
    assert isinstance(sampler, RejectionSampler) and batch.t.shape == batch.r.shape == (64,) and len(batch) == 64
    assert admissible(batch.sigma, batch.t, cfg.objective["t_margin"]).all() and (batch.sigma > 0).any()
    with pytest.raises(ValueError, match="time sampler"):
        stream(load("configs/imf.yaml", ["slug=test", "data.n=2000", "train.sampling=rejection"]), data, 64, 0)


def test_time_first_stream_carries_the_times_and_the_training_loop_selects_it():
    """`train.sampling: time_first` builds the stream from the objective's time sampler; the batches carry
    (t, r) and only admissible samples; `uniform` (the default) is the old stream; other objectives are refused."""
    from nrfm.path import admissible
    from nrfm.training import stream
    noisy = "corruption={clean_frac: 0.25, ops: [{name: additive, noise: gaussian, sigma: 0.5}]}"
    cfg = load("configs/noise_robust_imf.yaml", ["slug=test", "data.n=2000", noisy, "train.sampling=time_first"])
    data = build_dataset(cfg)
    minibatches, sampler = stream(cfg, data, 64, rank=0)
    batch = next(minibatches)
    assert sampler is not None and batch.t.shape == batch.r.shape == (64,) and len(batch) == 64
    assert admissible(batch.sigma, batch.t, cfg.objective["t_margin"]).all()
    assert (batch.sigma > 0).any()  # noisy samples do take part, at admissible times
    minibatches, sampler = stream(load("configs/noise_robust_imf.yaml", ["slug=test", "data.n=2000", noisy]), data, 64, 0)
    assert sampler is None and next(minibatches).t is None
    with pytest.raises(ValueError, match="time sampler"):
        stream(load("configs/imf.yaml", ["slug=test", "data.n=2000", "train.sampling=time_first"]), data, 64, 0)
    with pytest.raises(ValueError, match="uniform, time_first or rejection"):
        stream(load("configs/imf.yaml", ["slug=test", "data.n=2000", "train.sampling=omni"]), data, 64, 0)
