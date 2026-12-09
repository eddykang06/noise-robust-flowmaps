"""scripts/tools/import_imf.py on CPU with a small imfDiT: an official-style checkpoint (`net.` prefix, no
auxiliary v-head) becomes a run directory whose EMA network carries exactly those weights."""

import pytest
import torch

from scripts.tools.import_imf import import_imf
from nrfm.config import kwargs, load
from nrfm.models import MODELS
from nrfm.training import load_run

SMALL = ["model.depth=2", "model.aux_head_depth=1", "model.hidden_size=64", "model.num_heads=4"]


def official(tmp_path, drop=("v_heads.",)):
    cfg = load("configs/imagenet.yaml", ["slug=x", *SMALL])
    torch.manual_seed(7)
    sd = MODELS[cfg.model["name"]](**kwargs(cfg.model)).state_dict()
    sd = {f"net.{k}": v for k, v in sd.items() if not k.startswith(drop)}
    torch.save(sd, tmp_path / "official.pth")
    return sd


def test_official_weights_become_the_runs_ema(tmp_path):
    sd = official(tmp_path)
    import_imf(tmp_path / "official.pth", tmp_path / "run", SMALL)
    _, net, step = load_run(tmp_path / "run")
    ours = net.state_dict()
    assert step == 0 and all(torch.equal(ours[k.removeprefix("net.")].cpu(), v) for k, v in sd.items())


def test_any_other_missing_key_is_an_error(tmp_path):
    official(tmp_path, drop=("v_heads.", "x_embedder."))
    with pytest.raises(ValueError, match="does not fit"):
        import_imf(tmp_path / "official.pth", tmp_path / "run", SMALL)
