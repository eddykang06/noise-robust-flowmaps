"""Write an official iMF PyTorch checkpoint (huggingface.co/Lyy0725/iMF, e.g. iMF-B-2.pth) as a run
directory that scripts/eval/final_eval.py scores: <run_dir>/config.yaml (configs/imagenet.yaml, with any
overrides) and ckpt.pt (`ema`: the official weights, `step` 0). The inference checkpoint has no
auxiliary v-head (training only; sampling uses u), which keeps its initialization; any other missing
or unexpected key is an error.

    python -m scripts.tools.import_imf <checkpoint.pth> <run_dir> [key=value ...]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from nrfm.config import kwargs, load
from nrfm.models import MODELS


def import_imf(path: Path, run_dir: Path, overrides: list[str] = ()):
    cfg = load("configs/imagenet.yaml", ["slug=imf-official", *overrides])
    torch.manual_seed(cfg.seed)
    net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
    official = {k.removeprefix("net."): v for k, v in torch.load(path, map_location="cpu").items()}
    missing, unexpected = net.load_state_dict(official, strict=False)
    if unexpected or not all(k.startswith("v_heads.") for k in missing):
        raise ValueError(f"{path} does not fit {cfg.model['name']}: missing {missing}, unexpected {unexpected}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    torch.save({"ema": net.state_dict(), "step": 0}, run_dir / "ckpt.pt")
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    import_imf(args.checkpoint, args.run_dir, args.overrides)
