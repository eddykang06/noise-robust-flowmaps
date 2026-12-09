"""Flow-map networks with the iMF signature

    net(z, t, h, omega, t_min, t_max, y) -> (u, v)

h = t - r, u is the average velocity over [r, t], v the auxiliary velocity head,
omega and [t_min, t_max] the guidance scale and interval, y the class label
(`num_classes` is the null class). As in iMF, networks see h but not t.

`imfDiT.py`, `embedder.py` and `torch_models.py` are the official iMF network
(github.com/Lyy-iiis/imeanflow, branch `torch`, commit 0468798, MIT license in
`LICENSE-imeanflow`), copied unchanged except for package-relative imports
(`from models.x` -> `from .x`); `tests/test_models.py` checks them against the
upstream SHA-256. `mlp.py` is this repo's toy analogue. `meanflow/` is MeanFlow's CIFAR-10 U-Net
(github.com/Gsunshine/py-meanflow, CC BY-NC-SA 4.0), behind the same signature.

`build(model)` makes the network a config's `model` section names; `layerscale_init` sets every residual gate's
initial value after construction (vendored code stays upstream).
"""

from functools import partial

import torch
from torch import nn

from nrfm.config import kwargs
from nrfm.models import imfDiT
from nrfm.models.meanflow import MFUNet
from nrfm.models.mlp import MLP

MODELS = {
    "mlp": MLP,
    "imfDiT_B_2": imfDiT.imfDiT_B_2,
    "imfDiT_M_2": imfDiT.imfDiT_M_2,
    "imfDiT_L_2": imfDiT.imfDiT_L_2,
    "imfDiT_XL_2": imfDiT.imfDiT_XL_2,
    "mf_unet": MFUNet,   # MeanFlow's CIFAR-10 U-Net (src/nrfm/models/meanflow/), (u, None) behind the same signature
    "mf_unet_hagen256": partial(MFUNet, arch="hagen256"),   # the same family for 1-channel 256 x 256 Hagen tiles
    "mf_unet_hagen512": partial(MFUNet, arch="hagen512"),   # and for native 512 x 512 Hagen tiles
}


def build(model: dict) -> nn.Module:
    """The network of a config's `model` section; `layerscale_init` sets the initial value of every residual gate
    (attn_scale, mlp_scale; 0 in the vendored code, as official; CaiT uses 0.1) after construction, so the vendored
    code stays upstream and no random number is drawn."""
    options = kwargs(model)
    gates = options.pop("layerscale_init", None)
    net = MODELS[model["name"]](**options)
    if gates is not None:
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name.endswith(("attn_scale", "mlp_scale")):
                    p.fill_(gates)
    return net
