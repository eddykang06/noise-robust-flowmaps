"""OpenPhenom-S/16 embeddings (Recursion's channel-agnostic MAE, Hugging Face recursionpharma/OpenPhenom at REVISION;
Non-Commercial EULA, academic use). Its encoder is rebuilt from the pinned repository's own modules (vit.py,
mae_modules.py; they need only timm) as MAEModel.__init__ builds it, with the `encoder.*` weights of model.safetensors
(checked against WEIGHTS_SHA256), and `predict` reproduces MAEModel.predict with return_channelwise_embeddings False:
uint8 pixels / 255, per-image per-channel instance norm, the ViT's forward_features, and the mean of the patch tokens
(class token dropped), 384-d. transformers, which MAEModel subclasses, is not needed (its versions that load this
code require huggingface_hub < 1). Images: uint8 [B, C, 256, 256], any C."""
import hashlib
import importlib.util
import sys
from functools import cache

import torch
import torch.nn as nn

from nrfm.data import DEVICE

REPO, REVISION = "recursionpharma/OpenPhenom", "0f92333685f6e9f031b804c70fe246f9b05ae90d"
WEIGHTS_SHA256 = "f6e5f1c97101331b1574c9e4b99623260191c55eea5d98e40460849c0e4c4d47"
SIDE = 256


@cache
def encoder() -> nn.Module:
    """The pinned encoder, weights checked, in eval mode on DEVICE (downloaded once to <data root>/weights)."""
    from huggingface_hub import snapshot_download
    from nrfm.datasets import root
    path = root() / "weights" / f"openphenom-{REVISION[:12]}"
    snapshot_download(REPO, revision=REVISION, local_dir=path, allow_patterns=["*.py", "model.safetensors"])
    h = hashlib.sha256()
    with open(path / "model.safetensors", "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    assert h.hexdigest() == WEIGHTS_SHA256, f"{path / 'model.safetensors'}: sha256 {h.hexdigest()}, not the pinned one"
    spec = importlib.util.spec_from_file_location("openphenom", path / "__init__.py", submodule_search_locations=[str(path)])
    sys.modules["openphenom"] = importlib.util.module_from_spec(spec)
    from openphenom.mae_modules import MAEEncoder
    from openphenom.vit import sincos_positional_encoding_vit, vit_small_patch16_256
    net = MAEEncoder(vit_backbone=sincos_positional_encoding_vit(vit_backbone=vit_small_patch16_256(global_pool="avg")),
                     max_in_chans=11, channel_agnostic=True)
    with open(path / "model.safetensors", "rb") as f:   # a torch pickle despite its name: a file object skips the
        state = torch.load(f, map_location="cpu")["state_dict"]   # extension dispatch to the safetensors loader
    net.load_state_dict({k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}, strict=True)
    return net.eval().to(DEVICE)


@torch.no_grad()
def predict(images: torch.Tensor) -> torch.Tensor:
    """MAEModel.predict: [B, C, 256, 256] uint8 -> [B, 384] float32."""
    assert images.dtype == torch.uint8 and images.shape[-2:] == (SIDE, SIDE), (images.dtype, images.shape)
    x = images.to(DEVICE).float() / 255.0
    x = nn.functional.instance_norm(x)
    tokens = encoder().vit_backbone.forward_features(x)
    return tokens[:, 1:].mean(1).float()


def features(images: torch.Tensor, batch: int = 256) -> torch.Tensor:
    """The actin channel (C = 1) of uint8 RGB-replicated images [B, 3, 256, 256] (`to_images`), embedded."""
    return torch.cat([predict(chunk[:, :1].contiguous()) for chunk in images.split(batch)])
