"""imfDiT's LayerScale gate init (model.layerscale_init): 0 by default, as official, bitwise; a nonzero value changes
only the gates, and lets tokens mix from the start."""

import torch

from nrfm.models import build

TINY = {"name": "imfDiT_B_2", "input_size": 16, "patch_size": 4, "in_channels": 1, "num_classes": 0,
        "hidden_size": 64, "depth": 4, "num_heads": 4, "aux_head_depth": 1}


def model(**extra):
    torch.manual_seed(0)
    return build({**TINY, **extra})


def test_default_is_zero_bitwise_and_a_value_changes_only_the_gates():
    default, zero, cait = model().state_dict(), model(layerscale_init=0.0).state_dict(), model(layerscale_init=0.1).state_dict()
    assert all(torch.equal(default[k], zero[k]) for k in default)
    gates = [k for k in default if k.endswith(("attn_scale", "mlp_scale"))]
    assert gates and all((default[k] == 0).all() and (cait[k] == 0.1).all() for k in gates)
    assert all(torch.equal(default[k], cait[k]) for k in default if k not in gates)


def test_tokens_mix_at_init_only_with_open_gates():
    z = torch.randn(1, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    dz = z.clone()
    dz[..., :4, :4] += 1.0   # the first patch
    args = (torch.ones(1), torch.ones(1), torch.ones(1), torch.zeros(1), torch.ones(1), torch.zeros(1, dtype=torch.long))
    for init, mixes in ((0.0, False), (0.1, True)):
        net = model(layerscale_init=init)
        for p in net.u_final_layer.parameters():   # the final layer is zero at init: open it to see the tokens
            torch.nn.init.normal_(p, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            change = (net(dz, *args)[0] - net(z, *args)[0])[..., 4:, 4:].abs().max()
        assert (change > 1e-6) == mixes, (init, change)
