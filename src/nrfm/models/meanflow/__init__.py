"""MeanFlow's CIFAR-10 network (Geng et al. 2025, "Mean Flows for One-step Generative Modeling",
arXiv 2505.13447; official PyTorch code github.com/Gsunshine/py-meanflow, commit 1f6d72d): EDM's
SongUNet in its NCSN++ form with two time embeddings, t and h = t - r (about 55M parameters).
`unet.py`, `groupnorm.py` and `augment.py` are upstream's `meanflow/models/` files, copied unchanged
(CC BY-NC-SA 4.0, `LICENSE-py-meanflow`; EDM-derived); `CONFIG` is upstream's
`models/model_configs.py`, with `augment_dim` 6 when EDM augmentation is on, as upstream sets it.

`MFUNet`'s SongUNet options (`SONG`: img_resolution, in_channels, out_channels, channel_mult, num_blocks,
attn_resolutions, model_channels) default to that CIFAR-10 config exactly, so a config that sets none builds the
same network; other image sizes and channel counts (e.g. Hagen: 1 channel at 256) set them.

`MFUNet` gives the network this repo's signature net(z, t, h, omega, t_min, t_max, y) -> (u, None)
(src/nrfm/models/__init__.py): unconditional and unguided, as MeanFlow's CIFAR-10 model, so omega, the
interval and y are ignored, and there is no auxiliary v-head (None). `aug` passes EDM augmentation
labels (src/nrfm/objectives/noise_robust_mf.py), None at sampling.
"""

from torch import nn

from nrfm.models.meanflow.unet import SongUNet

CONFIG = {"img_resolution": 32, "in_channels": 3, "out_channels": 3, "channel_mult_noise": 2,
          "resample_filter": [1, 3, 3, 1], "channel_mult": [2, 2, 2], "encoder_type": "standard",
          "decoder_type": "standard"}


SONG = ("img_resolution", "in_channels", "out_channels", "channel_mult", "num_blocks", "attn_resolutions",
        "model_channels")


class MFUNet(nn.Module):
    num_classes = 0  # unconditional: the null class only

    def __init__(self, dropout: float = 0.2, augment_dim: int = 6, **song):
        super().__init__()
        if unknown := set(song) - set(SONG):
            raise ValueError(f"mf_unet options are {SONG}, not {sorted(unknown)}")
        self.net = SongUNet(**{**CONFIG, **song}, dropout=dropout, augment_dim=augment_dim)

    def forward(self, z, t, h, omega=None, t_min=None, t_max=None, y=None, aug=None):
        return self.net(z, (t, h), aug), None
