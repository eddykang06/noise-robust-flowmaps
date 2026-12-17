"""The CIFAR-10 robustness experiments (configs/cifar10/): fixed splits, seeded and per-sample-level
noise, Laplace noise, the controls' configs, the objective's opt-in for blur, and the Omni classifier."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from nrfm import corrupt as corrupt_module
from nrfm.config import kwargs, load
from nrfm.corrupt import QUANTILES, corrupt, save_split
from nrfm.data import Batch
from nrfm.objectives import OBJECTIVES
from nrfm.omni_classifier import Classifier, annotate_levels, grid, pools, summary, to_sigma
from nrfm.sigma_estimator import fingerprint

CONFIGS = Path("configs/cifar10")
RUNS = {  # run number in the brief -> config
    1: "clean10_only", 2: "clean100", 3: "clean10_gauss-std0.25_known", 4: "clean10_gauss-std0.50_known",
    5: "clean10_gauss-std0.75_known", 6: "clean10_laplace-std0.50_as-gauss", 7: "clean10_uniform-std0.50_as-gauss",
    8: "clean10_blur0.8_naive", 9: "clean10_blur0.8_omni", 10: "clean10_noblur-gauss-omnilevels_twin"}
IMF = "clean100_imf"  # run 2 with Improved MeanFlow's network, objective and recipe, no adaptive weight
NORMP05 = "clean10_gauss-std0.50_known_normp0.5"  # run 4 with norm_p 0.5 instead of MeanFlow's 0.75
TIMEFIRST = "clean10_gauss-std0.50_known_timefirst"  # run 4 with time-first sampling (nothing masked)
REJECTION = "clean10_gauss-std0.50_known_rejection"  # run 4 with rejection sampling (nothing masked, the original draw kept)
REJECTION5 = "clean10_gauss-std0.75_known_rejection"  # run 5 with rejection sampling
NAIVE4 = "clean10_gauss-std0.50_naive"  # run 4 with the level passed 0: noisy images train as clean (data.as_clean)
TIMEMATCH = "clean10_timematch-gauss-std0.50"  # the rejection variant's time-matched clean control (data.phantom_noisy)


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("NRFM_DATA", str(tmp_path))
    corrupt_module.load_levels.cache_clear()
    yield tmp_path
    corrupt_module.load_levels.cache_clear()


def images(n, gen):
    return Batch(x=torch.rand(n, 3, 8, 8, generator=gen) * 2 - 1, sigma=torch.zeros(n), cond=torch.arange(n) % 10)


def config(run: int):
    return load(str(CONFIGS / f"{RUNS[run]}.yaml"))


def diff(a: dict, b: dict, prefix="") -> set:
    """Dotted keys at which two nested dicts (and lists, by position) differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set().union(*[diff(a.get(k), b.get(k), f"{prefix}{k}.") for k in a.keys() | b.keys()])
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return set().union(set(), *[diff(x, y, f"{prefix}{i}.") for i, (x, y) in enumerate(zip(a, b))])
    return set() if a == b else {prefix[:-1]}


def run_diff(i: int, j: int) -> set:
    a, b = asdict(config(i)), asdict(config(j))
    return diff(a, b) - {"slug"}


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


# --- configs -------------------------------------------------------------------------------------

TIME_FIRST_RUNS = ()  # all ten runs use the original stream (runs 9 and 10 put back before 9 ran: user decision, December 9)


def test_slugs_are_unique_and_every_run_trains_the_same_way():
    """One recipe for all ten runs, but for the minibatch stream: TIME_FIRST_RUNS sample time-first (src/nrfm/data.py),
    the others the old way (no `train.sampling` key: uniform images, noisy samples masked below their level)."""
    cfgs = {i: config(i) for i in RUNS}
    assert len({c.slug for c in cfgs.values()}) == len(RUNS)
    for i, c in cfgs.items():
        assert c.slug == f"cifar10_{RUNS[i]}"
        for section in ("seed", "model", "objective", "sampler", "metric", "final_eval"):
            assert getattr(c, section) == getattr(cfgs[4], section), (i, section)
        assert {k: v for k, v in c.train.items() if k != "sampling"} == cfgs[4].train, i
        assert c.train.get("sampling") == ("time_first" if i in TIME_FIRST_RUNS else None), i


def test_every_meanflow_config_keeps_meanflows_adaptive_weight():
    """MeanFlow's CIFAR-10 norm_p (py-meanflow scripts/cifar10_v0.sh); plain squared error (0) diverged."""
    meanflow = [p for p in CONFIGS.glob("*.yaml") if p.stem not in (IMF, NORMP05)]
    assert len(meanflow) == len(RUNS) + 6  # the ten runs, the Omni classifier, the time-first, two rejection and the naive variants, the time-matched control
    for path in meanflow:
        assert load(str(path)).objective["norm_p"] == 0.75, path.name


def test_normp05_run_is_run_4_with_a_weaker_adaptive_weight():
    """configs/cifar10/clean10_gauss-std0.50_known_normp0.5.yaml: run 4 with norm_p 0.5, nothing else changed."""
    variant = load(str(CONFIGS / f"{NORMP05}.yaml"))
    assert variant.slug == f"cifar10_{NORMP05}"
    assert diff(asdict(variant), asdict(config(4))) == {"slug", "objective.norm_p"}
    assert variant.objective["norm_p"] == 0.5


def test_timefirst_run_is_run_4_with_time_first_sampling():
    """configs/cifar10/clean10_gauss-std0.50_known_timefirst.yaml: run 4 with `train.sampling: time_first`,
    nothing else changed; run 4 (no `sampling` key) samples the old way."""
    variant = load(str(CONFIGS / f"{TIMEFIRST}.yaml"))
    assert variant.slug == f"cifar10_{TIMEFIRST}"
    assert diff(asdict(variant), asdict(config(4))) == {"slug", "train.sampling"}
    assert variant.train["sampling"] == "time_first" and "sampling" not in config(4).train


def test_rejection_run_is_run_4_with_rejection_sampling():
    """configs/cifar10/clean10_gauss-std0.50_known_rejection.yaml: run 4 with `train.sampling: rejection`,
    nothing else changed; it differs from the time-first variant only in the sampling mode and the slug."""
    variant = load(str(CONFIGS / f"{REJECTION}.yaml"))
    assert variant.slug == f"cifar10_{REJECTION}"
    assert diff(asdict(variant), asdict(config(4))) == {"slug", "train.sampling"}
    assert variant.train["sampling"] == "rejection" and "sampling" not in config(4).train
    assert diff(asdict(variant), asdict(load(str(CONFIGS / f"{TIMEFIRST}.yaml")))) == {"slug", "train.sampling"}


def test_rejection_run_5_is_run_5_with_rejection_sampling():
    """configs/cifar10/clean10_gauss-std0.75_known_rejection.yaml: run 5 with `train.sampling: rejection`, nothing else
    changed; it differs from run 4's rejection variant only in the noise std (and the level passed) and the slug."""
    variant = load(str(CONFIGS / f"{REJECTION5}.yaml"))
    assert variant.slug == f"cifar10_{REJECTION5}"
    assert diff(asdict(variant), asdict(config(5))) == {"slug", "train.sampling"}
    assert variant.train["sampling"] == "rejection" and "sampling" not in config(5).train
    assert diff(asdict(variant), asdict(load(str(CONFIGS / f"{REJECTION}.yaml")))) == \
        diff(asdict(config(5)), asdict(config(4))) | {"slug"}

def test_timematch_run_is_the_rejection_run_with_phantom_noisy_sampling():
    """configs/cifar10/clean10_timematch-gauss-std0.50.yaml: run 4's rejection variant with `data.phantom_noisy: true`,
    nothing else changed: it describes the same stored set (same fingerprint: the sampler runs on its levels and seed),
    keeps rejection sampling, and trains the clean images alone (src/nrfm/training.py)."""
    variant, rejection = load(str(CONFIGS / f"{TIMEMATCH}.yaml")), load(str(CONFIGS / f"{REJECTION}.yaml"))
    assert variant.slug == f"cifar10_{TIMEMATCH}"
    assert diff(asdict(variant), asdict(rejection)) == {"slug", "data.phantom_noisy"}
    assert variant.data["phantom_noisy"] is True and "phantom_noisy" not in rejection.data
    assert fingerprint(variant) == fingerprint(rejection)
    assert variant.train["sampling"] == "rejection" and variant.data["keep_noisy"] and not variant.data.get("as_clean")
    assert diff(asdict(variant), asdict(config(1))) == {"slug", "data.phantom_noisy", "data.keep_noisy", "train.sampling"}


def test_phantom_sampler_on_run_4s_levels_trains_clean_images_at_the_rejection_streams_times():
    """The control's stream built as training builds it, on run 4's pattern of levels (10% clean, 90% at sigma 0.5):
    (t, r) bitwise the rejection sampler's, every slot one of the clean images, the clean images drawn uniformly."""
    from functools import partial

    from nrfm.data import PhantomNoisy, RejectionSampler
    from nrfm.objectives import TIME_SAMPLERS
    from nrfm.path import time_threshold
    o = load(str(CONFIGS / f"{TIMEMATCH}.yaml")).objective
    sigma = torch.where(torch.arange(5000) % 10 == 0, 0.0, 0.5)
    times = partial(TIME_SAMPLERS[o["name"]], **kwargs(o))
    make = lambda: RejectionSampler(time_threshold(sigma, o["t_margin"]), 128, times, 42)
    ref, ours = make(), PhantomNoisy(make(), sigma > 0, 42)
    positions = []
    for _ in range(1500):
        (index, t, r), (position, t2, r2) = next(ref), next(ours)
        assert torch.equal(t, t2) and torch.equal(r, r2) and (position < 500).all() and (position >= 0).all()
        positions.append(position)
    counts = torch.bincount(torch.cat(positions), minlength=500).float()  # ~384 draws per clean image
    assert counts.min() > 0.7 * counts.mean() and counts.max() < 1.3 * counts.mean()


def test_naive_run_is_run_4_with_the_level_passed_0():
    """configs/cifar10/clean10_gauss-std0.50_naive.yaml: run 4 with `data.as_clean: true`, nothing else changed
    (the original minibatch stream, no `train.sampling`); run 4 (no `as_clean` key) trains at the true level."""
    variant = load(str(CONFIGS / f"{NAIVE4}.yaml"))
    assert variant.slug == f"cifar10_{NAIVE4}"
    assert diff(asdict(variant), asdict(config(4))) == {"slug", "data.as_clean"}
    assert variant.data["as_clean"] is True and "as_clean" not in config(4).data and "sampling" not in variant.train
    assert fingerprint(variant) == fingerprint(config(4))  # the same stored training set
    assert variant.objective["nongaussian"] == "as_gaussian"  # the flagged samples train at their recorded level, 0


def test_timefirst_sampler_on_run_4s_levels_masks_nothing():
    """The sampler built as training builds it, on run 4's pattern of levels (10% clean, 90% at sigma 0.5):
    every slot admissible, clean images alone fill the slots below the noisy images' threshold."""
    from functools import partial

    from nrfm.data import TimeFirstSampler
    from nrfm.objectives import TIME_SAMPLERS
    from nrfm.path import admissible, time_threshold
    cfg = load(str(CONFIGS / f"{TIMEFIRST}.yaml"))
    o = cfg.objective
    sigma = torch.where(torch.arange(5000) % 10 == 0, 0.0, 0.5)
    sampler = TimeFirstSampler(time_threshold(sigma, o["t_margin"]), 128, partial(TIME_SAMPLERS[o["name"]], **kwargs(o)), 42)
    threshold = 0.5 / 1.5 + o["t_margin"]
    for _ in range(100):
        index, t, r = next(sampler)
        assert admissible(sigma[index], t, o["t_margin"]).all()
        assert (sigma[index[t <= threshold]] == 0).all() and (t > threshold).any()


def test_rejection_sampler_on_run_4s_levels_masks_nothing_and_keeps_the_masked_law():
    """The sampler built as training builds it, on run 4's pattern of levels (10% clean, 90% at sigma 0.5):
    every slot admissible, clean images alone below the noisy images' threshold, and the share of slots below
    it is the masked stream's: P(t < thr | kept) = 0.1 P(t < thr) / (0.1 + 0.9 P(t > thr)), ~13% for ~61%."""
    from functools import partial

    from nrfm.data import RejectionSampler
    from nrfm.objectives import TIME_SAMPLERS
    from nrfm.path import admissible, time_threshold
    cfg = load(str(CONFIGS / f"{REJECTION}.yaml"))
    o = cfg.objective
    sigma = torch.where(torch.arange(5000) % 10 == 0, 0.0, 0.5)
    times = partial(TIME_SAMPLERS[o["name"]], **kwargs(o))
    sampler = RejectionSampler(time_threshold(sigma, o["t_margin"]), 128, times, 42)
    threshold = 0.5 / 1.5 + o["t_margin"]
    draws = [next(sampler) for _ in range(400)]
    for index, t, r in draws:
        assert admissible(sigma[index], t, o["t_margin"]).all() and (t >= r).all()
        assert (sigma[index[t <= threshold]] == 0).all()
    t = torch.cat([d[1] for d in draws])
    t_ref, _ = times(200_000, torch.Generator().manual_seed(7))  # the objective's own time law
    below = (t_ref < threshold).float().mean()
    expected = 0.1 * below / (0.1 + 0.9 * (1 - below))
    assert abs(below - 0.61) < 0.02 and abs((t < threshold).float().mean() - expected) < 0.01


def test_ambient_mf_takes_the_batchs_times_when_set():
    """Under time-first sampling the batch carries (t, r); the loss uses them instead of drawing its own."""
    from dataclasses import replace

    from nrfm.objectives.noise_robust_mf import sample_tr_v0
    o = {k: v for k, v in kwargs(config(4).objective).items() if k != "augment"}
    torch.manual_seed(0)
    net = __import__("nrfm.models", fromlist=["MODELS"]).MODELS["mf_unet"](dropout=0.0, augment_dim=0)
    batch = Batch(x=torch.rand(4, 3, 32, 32) * 2 - 1, sigma=torch.tensor([0.0, 0.5, 0.0, 0.5]))
    torch.manual_seed(1)
    ref, ref_logs = OBJECTIVES["ambient_mf"](net, batch, **o)
    torch.manual_seed(1)
    t, r = sample_tr_v0(4, o["P_mean_t"], o["P_std_t"], o["P_mean_r"], o["P_std_r"], o["ratio"], "cpu")
    ours, logs = OBJECTIVES["ambient_mf"](net, replace(batch, t=t, r=r), **o)
    assert torch.equal(ours, ref) and logs["valid"] == ref_logs["valid"]
    t = torch.full((4,), 0.9)
    _, logs = OBJECTIVES["ambient_mf"](net, replace(batch, t=t, r=t / 2), **o)
    assert logs["valid"] == 1


def test_imf_run_is_clean100_with_imfs_network_objective_and_recipe():
    """configs/cifar10/clean100_imf.yaml: iMF-B/2's official values (github.com/Lyy-iiis/imeanflow, commit bf60cd7:
    configs/default.py, configs/train_config.yml) on clean100's data and evaluation, without iMF's adaptive weight."""
    imf, mf = load(str(CONFIGS / f"{IMF}.yaml")), config(2)
    assert imf.slug == f"cifar10_{IMF}"
    for section in ("seed", "data", "corruption", "sampler", "metric", "final_eval"):
        assert getattr(imf, section) == getattr(mf, section), section
    assert imf.corruption["clean_frac"] == 1.0 and imf.corruption["ops"] == []
    assert imf.model == {"name": "imfDiT_B_2", "input_size": 32, "in_channels": 3, "num_classes": 0}
    assert imf.objective == {"name": "imf", "P_mean": -0.4, "P_std": 1.0, "data_proportion": 0.5, "cfg_beta": 1.0,
                             "class_dropout_prob": 0.1, "norm_p": 0.0, "norm_eps": 0.01, "guidance": False}
    t = imf.train
    assert (t["batch_size"], t["lr"], t["adam_b2"], t["ema"]) == (1024, 1.0e-4, 0.95, 0.9999)
    assert t["warmup_steps"] == 10 * (50000 // 1024)  # warmup_epochs 10 of its drop_last loader
    assert (t["steps"], t["eval_every"]) == (mf.train["steps"], 5000)


def test_imf_run_weights_every_clean_sample_by_one():
    """At norm_p = 0 the iMF loss is the plain mean over the batch of each sample's squared errors of the
    compound V and the v-head: no adaptive weight, and (every sample clean) no noise-robust target or mask."""
    from nrfm.models.imfDiT import imfDiT
    from nrfm.objectives.imf import compound, sample_tr, v_cond_fn
    from nrfm.path import sq_err
    o = kwargs(load(str(CONFIGS / f"{IMF}.yaml")).objective)
    torch.manual_seed(0)
    net = imfDiT(input_size=8, patch_size=2, in_channels=3, hidden_size=32, depth=3, num_heads=2,
                 num_classes=0, aux_head_depth=1)
    for p in net.parameters():  # leave the zero-initialized output layers: a nonzero, sample-dependent loss
        torch.nn.init.normal_(p, std=0.05)
    x = torch.rand(6, 3, 8, 8) * 2 - 1
    torch.manual_seed(1)
    ours, _ = OBJECTIVES["imf"](net, Batch(x=x, sigma=torch.zeros(6)), **o)
    torch.manual_seed(1)
    t, r, _ = sample_tr(6, o["P_mean"], o["P_std"], o["data_proportion"], "cpu")
    e = torch.randn_like(x)
    t4 = t.view(-1, 1, 1, 1)
    z, target = (1 - t4) * x + t4 * e, e - x
    null, one, zero = torch.zeros(6, dtype=torch.long), torch.ones(6), torch.zeros(6)
    with torch.no_grad():
        v_c = v_cond_fn(net, z, t, one, null)
    V, v = compound(net, z, t, r, one, zero, one, null, v_c)
    per_sample = sq_err(V, target, None) + sq_err(v, target, None)
    assert per_sample.std() > 0.01 * per_sample.mean()  # samples differ (~6%), so a weighting would show at rtol 1e-6
    assert torch.allclose(ours, per_sample.mean(), rtol=1e-6)


@pytest.mark.parametrize("a,b,expected", [
    (6, 4, {"corruption.ops.0.noise"}),                         # wrong noise shape: only the distribution
    (7, 4, {"corruption.ops.0.noise"}),
    (3, 4, {"corruption.ops.0.sigma"}),                         # Gaussian levels
    (5, 4, {"corruption.ops.0.sigma"}),
    (1, 4, {"data.keep_noisy"}),                                # clean 10% only: run 4's split, noisy dropped
])
def test_controls_differ_in_exactly_one_thing(a, b, expected):
    assert run_diff(a, b) == expected


def test_omni_and_its_twin_differ_only_by_the_blur():
    omni, twin = config(9).corruption, config(10).corruption
    assert omni["ops"][0] == {"name": "blur", "sigma_px": 0.8} and omni["ops"][1:] == twin["ops"]
    assert {k: v for k, v in omni.items() if k != "ops"} == {k: v for k, v in twin.items() if k != "ops"}
    assert run_diff(9, 10) == {"corruption.ops"}  # and, above, only by the leading blur op
    naive = config(8).corruption
    assert naive["ops"] == omni["ops"][:1] and naive["split"] == omni["split"]


def test_classifier_reads_the_naive_blur_training_set():
    cls, naive, omni = load(str(CONFIGS / "classifier_blur0.8.yaml")), config(8), config(9)
    assert fingerprint(cls) == fingerprint(naive) and cls.model == naive.model and cls.train == naive.train
    assert cls.classifier["annotate"]["levels"] == omni.corruption["ops"][1]["levels"]


# --- objective and classifier --------------------------------------------------------------------

def test_ambient_objective_trains_blurred_samples_only_when_asked():
    cfg = config(8)
    net = None  # both checks raise before the network is called
    batch = Batch(x=torch.zeros(4, 3, 32, 32), sigma=torch.zeros(4), cond=torch.zeros(4, dtype=torch.long),
                  nongaussian=torch.tensor([False, True, False, False]))
    with pytest.raises(ValueError, match="non-Gaussian"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "nongaussian": "refuse"})
    with pytest.raises(ValueError, match="refuse or as_gaussian"):
        OBJECTIVES[cfg.objective["name"]](net, batch, **{**kwargs(cfg.objective), "nongaussian": "maybe"})


def test_classifier_is_the_flow_maps_encoder_with_one_logit():
    net = Classifier(config(8).model)
    assert hasattr(net, "unet") and not hasattr(net.unet, "dec")  # Ambient Omni's Half-UNet
    assert net(torch.randn(3, 3, 32, 32), torch.rand(3)).shape == (3,)


def test_ambient_mf_is_meanflow_on_clean_data():
    """At sigma = 0, without augmentation: upstream's loss (py-meanflow models/meanflow.py) on the same
    draws, with its adaptive weight."""
    from nrfm.objectives.noise_robust_mf import sample_tr_v0
    o = {k: v for k, v in kwargs(config(2).objective).items() if k not in ("augment", "nongaussian")}
    o["norm_p"] = 0.75
    torch.manual_seed(0)
    net = __import__("nrfm.models", fromlist=["MODELS"]).MODELS["mf_unet"](dropout=0.0, augment_dim=0)
    x = torch.rand(4, 3, 32, 32) * 2 - 1
    torch.manual_seed(1)
    ours, _ = OBJECTIVES["ambient_mf"](net, Batch(x=x, sigma=torch.zeros(4)), **o)
    torch.manual_seed(1)
    t, r = sample_tr_v0(4, o["P_mean_t"], o["P_std_t"], o["P_mean_r"], o["P_std_r"], o["ratio"], "cpu")
    e = torch.randn_like(x)
    t4, r4 = t.view(-1, 1, 1, 1), r.view(-1, 1, 1, 1)
    z, v = (1 - t4) * x + t4 * e, e - x
    u, dudt = torch.func.jvp(lambda z, t, r: net.net(z, (t.view(-1), (t - r).view(-1))), (z, t4, r4),
                             (v, torch.ones_like(t4), torch.zeros_like(r4)))
    l = ((u - (v - (t4 - r4) * dudt).detach()) ** 2).sum((1, 2, 3))
    upstream = (l / (l.detach() + o["norm_eps"]) ** 0.75).mean()
    assert torch.allclose(ours, upstream, rtol=1e-5)


def test_corrupted_images_get_only_noise_preserving_flips():
    from nrfm.objectives.noise_robust_mf import apply_augment
    torch.manual_seed(0)
    x = torch.randn(256, 3, 32, 32)
    corrupted = torch.arange(256) % 2 == 0
    pipe = config(4).objective["augment"]["pipe"]
    out, labels = apply_augment(x, corrupted, pipe, "flip")
    c = out[corrupted]
    same, flipped = (c == x[corrupted]).flatten(1).all(1), (c == x[corrupted].flip(-1)).flatten(1).all(1)
    assert (same | flipped).all() and (labels[corrupted][:, 1:] == 0).all()
    assert not (out[~corrupted] == x[~corrupted]).flatten(1).all(1).all()  # clean images: the full pipe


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
