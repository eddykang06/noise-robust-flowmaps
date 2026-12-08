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

`build(model)` makes the network a config's `model` section names. With `prediction: x` (as in pixel MeanFlow and
JiT) the network's two heads estimate the clean image and the flow-map quantities are derived from them,
u = (z - x_u) / t and v = (z - x_v) / t, t floored at T_MIN; the objectives, targets and loss are unchanged. Without
the key (the default) `build` returns the network itself, so existing configs and run ids are untouched.
`layerscale_init` sets every residual gate's initial value after construction (vendored code stays upstream).
"""

import torch
from torch import nn

from nrfm.config import kwargs
from nrfm.models import imfDiT
from nrfm.models.meanflow import MFUNet
from nrfm.models.mlp import MLP
from nrfm.path import bcast

T_MIN = 0.05   # JiT's floor on the time in the x-prediction denominator

MODELS = {
    "mlp": MLP,
    "imfDiT_B_2": imfDiT.imfDiT_B_2,
    "imfDiT_M_2": imfDiT.imfDiT_M_2,
    "imfDiT_L_2": imfDiT.imfDiT_L_2,
    "imfDiT_XL_2": imfDiT.imfDiT_XL_2,
    "mf_unet": MFUNet,   # MeanFlow's CIFAR-10 U-Net (src/nrfm/models/meanflow/), (u, None) behind the same signature
}


class XPrediction(nn.Module):
    """A network whose heads predict the clean image, read as the iMF signature (u, v)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.num_classes = net.num_classes

    def forward(self, z, t, h, *args, **kw):
        x_u, x_v = self.net(z, t, h, *args, **kw)
        s = bcast(t.clamp_min(T_MIN), z)
        return (z - x_u) / s, None if x_v is None else (z - x_v) / s


def build(model: dict) -> nn.Module:
    """The network of a config's `model` section; `prediction: x` wraps it in XPrediction; `layerscale_init` sets
    the initial value of every residual gate (attn_scale, mlp_scale; 0 in the vendored code, as official; CaiT uses 0.1),
    after construction, so the vendored code stays upstream and no random number is drawn."""
    options = kwargs(model)
    prediction = options.pop("prediction", "u")
    if prediction not in ("u", "x"):
        raise ValueError(f"model.prediction is u or x, not {prediction!r}")
    gates = options.pop("layerscale_init", None)
    net = MODELS[model["name"]](**options)
    if gates is not None:
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name.endswith(("attn_scale", "mlp_scale")):
                    p.fill_(gates)
    return XPrediction(net) if prediction == "x" else net
