"""MeanFlow (configs/cifar10.yaml, src/nrfm/objectives/noise_robust_mf.py, src/nrfm/models/meanflow/): kondylisjg's
setup (#20), restored. The vendored network is upstream's; on clean data the objective is upstream's loss."""
import hashlib
from pathlib import Path

import torch

from nrfm.config import kwargs, load
from nrfm.data import Batch
from nrfm.models import MODELS, build
from nrfm.objectives import OBJECTIVES
from nrfm.objectives.noise_robust_mf import apply_augment, sample_tr_v0

CONFIG = "configs/cifar10.yaml"
VENDORED = Path(__file__).resolve().parents[1] / "src/nrfm/models/meanflow"


def test_vendored_network_is_upstream():
    """The three files are copied unchanged: their hashes are pinned in tests/meanflow_upstream.sha256."""
    pins = dict(line.split()[::-1] for line in (Path(__file__).parent / "meanflow_upstream.sha256").read_text().splitlines())
    for name, sha in pins.items():
        assert hashlib.sha256((VENDORED / name).read_bytes()).hexdigest() == sha, name


def test_config_loads_and_builds():
    cfg = load(CONFIG, ["out_root=/tmp"])
    assert cfg.objective["name"] == "noise_robust_mf" and cfg.model["name"] == "mf_unet"
    assert cfg.objective["norm_p"] == 0.75  # MeanFlow's CIFAR-10 adaptive weight; plain squared error diverged (#20)
    net = build(cfg.model)
    assert 55e6 < sum(p.numel() for p in net.parameters()) < 57e6   # upstream's 55.9M


def test_noise_robust_mf_is_meanflow_on_clean_data():
    """At sigma = 0, without augmentation: upstream's loss (py-meanflow models/meanflow.py) on the same draws,
    with its adaptive weight."""
    o = {k: v for k, v in kwargs(load(CONFIG, ["out_root=/tmp"]).objective).items() if k not in ("augment", "nongaussian")}
    torch.manual_seed(0)
    net = MODELS["mf_unet"](dropout=0.0, augment_dim=0)
    x = torch.rand(4, 3, 32, 32) * 2 - 1
    torch.manual_seed(1)
    ours, _ = OBJECTIVES["noise_robust_mf"](net, Batch(x=x, sigma=torch.zeros(4)), **o)
    torch.manual_seed(1)
    t, r = sample_tr_v0(4, o["P_mean_t"], o["P_std_t"], o["P_mean_r"], o["P_std_r"], o["ratio"], "cpu")
    e = torch.randn_like(x)
    t4, r4 = t.view(-1, 1, 1, 1), r.view(-1, 1, 1, 1)
    z, v = (1 - t4) * x + t4 * e, e - x
    u, dudt = torch.func.jvp(lambda z, t, r: net.net(z, (t.view(-1), (t - r).view(-1))), (z, t4, r4),
                             (v, torch.ones_like(t4), torch.zeros_like(r4)))
    l = ((u - (v - (t4 - r4) * dudt).detach()) ** 2).sum((1, 2, 3))
    upstream = (l / (l.detach() + o["norm_eps"]) ** o["norm_p"]).mean()
    assert torch.allclose(ours, upstream, rtol=1e-5)


def test_corrupted_images_get_only_noise_preserving_flips():
    torch.manual_seed(0)
    x = torch.randn(256, 3, 32, 32)
    corrupted = torch.arange(256) % 2 == 0
    pipe = load(CONFIG, ["out_root=/tmp"]).objective["augment"]["pipe"]
    out, labels = apply_augment(x, corrupted, pipe, "flip")
    c = out[corrupted]
    same, flipped = (c == x[corrupted]).flatten(1).all(1), (c == x[corrupted].flip(-1)).flatten(1).all(1)
    assert (same | flipped).all() and (labels[corrupted][:, 1:] == 0).all()
    assert not (out[~corrupted] == x[~corrupted]).flatten(1).all(1).all()  # clean images: the full pipe


def test_meanflows_legacy_name_loads_old_run_dirs():
    """#20's runs were saved under `ambient_mf`; the name stays a load-only alias."""
    assert OBJECTIVES["ambient_mf"] is OBJECTIVES["noise_robust_mf"]
