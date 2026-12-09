"""MeanFlow's CIFAR-10 network (Geng et al. 2025, "Mean Flows for One-step Generative Modeling",
arXiv 2505.13447; official PyTorch code github.com/Gsunshine/py-meanflow, commit 1f6d72d): EDM's
SongUNet in its NCSN++ form with two time embeddings, t and h = t - r (about 55M parameters).
`unet.py`, `groupnorm.py` and `augment.py` are upstream's `meanflow/models/` files, copied unchanged
(CC BY-NC-SA 4.0, `LICENSE-py-meanflow`; EDM-derived); `CONFIG` is upstream's
`models/model_configs.py`, with `augment_dim` 6 when EDM augmentation is on, as upstream sets it.

Architectures are named entries of `ARCHS`, each a whole SongUNet configuration: `cifar10` is upstream's (the
default; `mf_unet`), `hagen256` the same family for 1-channel 256 x 256 Hagen tiles (`mf_unet_hagen256`): six levels
256 -> 8, attention at 16, 2 blocks per level as ADM's 256 x 256 U-Net, model_channels 64: at 128 channels (with 4 or
2 blocks) batch 64 runs out of memory on one 80 GB GPU with MeanFlow's JVP. `hagen512` (`mf_unet_hagen512`) is the
same for native 512 x 512 tiles: seven levels 512 -> 8, attention at 16.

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
ARCHS = {"cifar10": CONFIG,
         "hagen256": {**CONFIG, "img_resolution": 256, "in_channels": 1, "out_channels": 1,
                      "channel_mult": [1, 1, 2, 2, 4, 4], "attn_resolutions": [16], "num_blocks": 2,
                      "model_channels": 64},
         "hagen512": {**CONFIG, "img_resolution": 512, "in_channels": 1, "out_channels": 1,
                      "channel_mult": [1, 1, 2, 2, 4, 4, 4], "attn_resolutions": [16], "num_blocks": 2,
                      "model_channels": 64}}


class MFUNet(nn.Module):
    num_classes = 0  # unconditional: the null class only

    def __init__(self, dropout: float = 0.2, augment_dim: int = 6, arch: str = "cifar10"):
        super().__init__()
        self.net = SongUNet(**ARCHS[arch], dropout=dropout, augment_dim=augment_dim)

    def forward(self, z, t, h, omega=None, t_min=None, t_max=None, y=None, aug=None):
        return self.net(z, (t, h), aug), None
