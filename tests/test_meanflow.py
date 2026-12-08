"""The MeanFlow objective (pilot branch): at r = t without the adaptive weight it is flow matching on the u head."""

import torch

from nrfm.data import Batch
from nrfm.models import build
from nrfm.objectives import meanflow

TINY = {"name": "imfDiT_B_2", "input_size": 16, "patch_size": 4, "in_channels": 1, "num_classes": 0,
        "hidden_size": 64, "depth": 4, "num_heads": 4, "aux_head_depth": 1, "layerscale_init": 0.1}


def test_at_r_equals_t_it_is_flow_matching(monkeypatch):
    torch.manual_seed(0)
    net = build(TINY)
    for p in net.u_final_layer.parameters():   # zero at init: give the u head an output
        torch.nn.init.normal_(p, std=0.1)
    gen = torch.Generator().manual_seed(1)
    y, e, t = torch.randn(8, 1, 16, 16, generator=gen), torch.randn(8, 1, 16, 16, generator=gen), torch.rand(8, generator=gen)
    monkeypatch.setattr(meanflow, "sample_tr", lambda *a: (t, t))
    monkeypatch.setattr(torch, "randn_like", lambda x: e)
    got, _ = meanflow.loss(net, Batch(x=y, sigma=torch.zeros(8)), -0.4, 1.0, -0.4, 1.0, 0.25, 0.0, 1e-3, 0.05)
    z = (1 - t[:, None, None, None]) * y + t[:, None, None, None] * e
    u = net(z, t, torch.zeros(8), torch.ones(8), torch.zeros(8), torch.ones(8), torch.zeros(8, dtype=torch.long))[0]
    assert torch.allclose(got, ((u - (e - y)) ** 2).flatten(1).sum(1).mean(), rtol=1e-5)


def test_a_step_runs_with_the_adaptive_weight():
    torch.manual_seed(0)
    net = build(TINY)
    loss, logs = meanflow.loss(net, Batch(x=torch.randn(4, 1, 16, 16), sigma=torch.zeros(4)), -0.4, 1.0, -0.4, 1.0,
                               0.25, 1.0, 1e-3, 0.05)
    loss.backward()
    assert torch.isfinite(loss) and logs["valid"] == 1
