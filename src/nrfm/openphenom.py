"""OpenPhenom-S/16 embeddings (Recursion's channel-agnostic MAE, Hugging Face recursionpharma/OpenPhenom at REVISION;
Non-Commercial EULA, academic use). Its encoder is rebuilt from the pinned repository's own modules (vit.py,
mae_modules.py; they need only timm) as MAEModel.__init__ builds it, with the `encoder.*` weights of model.safetensors
(checked against WEIGHTS_SHA256), and `predict` reproduces MAEModel.predict with return_channelwise_embeddings False:
uint8 pixels / 255, per-image per-channel instance norm, the ViT's forward_features, and the mean of the patch tokens
(class token dropped), 384-d. transformers, which MAEModel subclasses, is not needed (its versions that load this
code require huggingface_hub < 1). The files come from the Hugging Face cache (downloaded once at the pinned revision).
`features` is the evaluation's entry: the actin channel of `to_images` output, C = 1 at 256 x 256 uint8."""
import hashlib
import importlib.util
import sys
from functools import cache
from pathlib import Path

import torch
import torch.nn as nn

from nrfm.data import DEVICE

REPO, REVISION = "recursionpharma/OpenPhenom", "0f92333685f6e9f031b804c70fe246f9b05ae90d"
WEIGHTS_SHA256 = "f6e5f1c97101331b1574c9e4b99623260191c55eea5d98e40460849c0e4c4d47"
SIDE = 256


def files() -> Path:
    """The pinned revision's code and weights in the Hugging Face cache; a clear error if they cannot be had."""
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=["*.py", "model.safetensors"]))
    except Exception as e:
        raise RuntimeError(f"OpenPhenom weights unavailable: {REPO} at revision {REVISION} is neither in the Hugging "
                           f"Face cache nor downloadable ({type(e).__name__}: {e})") from e


@cache
def encoder() -> nn.Module:
    """The pinned encoder, weights checked, in eval mode on DEVICE."""
    path = files()
    h = hashlib.sha256()
    with open(path / "model.safetensors", "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != WEIGHTS_SHA256:
        raise RuntimeError(f"{path / 'model.safetensors'}: sha256 {h.hexdigest()}, not the pinned {WEIGHTS_SHA256}")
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
    """MAEModel.predict: uint8 [B, C, 256, 256] -> [B, 384] float32."""
    if images.dtype != torch.uint8 or images.dim() != 4 or tuple(images.shape[-2:]) != (SIDE, SIDE):
        raise ValueError(f"OpenPhenom takes uint8 [B, C, {SIDE}, {SIDE}] images, not {images.dtype} {tuple(images.shape)}")
    x = images.to(DEVICE).float() / 255.0
    x = nn.functional.instance_norm(x)
    tokens = encoder().vit_backbone.forward_features(x)
    return tokens[:, 1:].mean(1).float()


def features(images: torch.Tensor, batch: int = 256) -> torch.Tensor:
    """Embeddings of grey uint8 images [B, 1, 256, 256], or of `to_images` output [B, 3, 256, 256] whose three channels
    are copies (the actin channel, fed as C = 1); any other input raises ValueError."""
    if images.dtype != torch.uint8 or images.dim() != 4 or images.shape[1] not in (1, 3) \
            or tuple(images.shape[-2:]) != (SIDE, SIDE):
        raise ValueError(f"OpenPhenom features take uint8 [B, 1 or 3, {SIDE}, {SIDE}] grey images, not "
                         f"{images.dtype} {tuple(images.shape)}")
    if images.shape[1] == 3 and not (torch.equal(images[:, 0], images[:, 1]) and torch.equal(images[:, 0], images[:, 2])):
        raise ValueError("OpenPhenom features: 3-channel input must be one grey channel repeated (to_images output)")
    return torch.cat([predict(chunk[:, :1].contiguous()) for chunk in images.split(batch)])
