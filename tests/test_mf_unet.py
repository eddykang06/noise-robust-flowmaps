"""MeanFlow U-Net architectures (src/nrfm/models/meanflow/: ARCHS): `mf_unet` is py-meanflow's CIFAR-10 network exactly
(its run id pinned in test_sigma_estimator); `mf_unet_hagen256` and `mf_unet_hagen512` are the same family for 1-channel 256 x 256 and 512 x 512 tiles."""

import torch

from nrfm.models import MODELS
from nrfm.models.meanflow.unet import SongUNet

UPSTREAM = {"img_resolution": 32, "in_channels": 3, "out_channels": 3, "channel_mult_noise": 2,
            "resample_filter": [1, 3, 3, 1], "channel_mult": [2, 2, 2], "encoder_type": "standard",
            "decoder_type": "standard"}   # py-meanflow models/model_configs.py


def test_mf_unet_is_py_meanflows_cifar_network_bitwise():
    torch.manual_seed(0)
    ours = MODELS["mf_unet"](dropout=0.2, augment_dim=6).net.state_dict()
    torch.manual_seed(0)
    upstream = SongUNet(**UPSTREAM, dropout=0.2, augment_dim=6).state_dict()
    assert ours.keys() == upstream.keys() and all(torch.equal(ours[k], upstream[k]) for k in ours)


def test_the_hagen_architecture_is_one_channel_at_256():
    net = MODELS["mf_unet_hagen256"](dropout=0.2, augment_dim=0).net
    assert net.enc["256x256_conv"].weight.shape[1] == 1 and net.dec["256x256_aux_conv"].weight.shape[0] == 1
    heads = lambda res: [b.num_heads for k, b in net.enc.items() if k.startswith(f"{res}x{res}_block")]
    assert any(heads(16)) and not any(heads(32)) and "8x8_down" in net.enc   # attention at 16 only; six levels to 8


def test_the_hagen512_architecture_is_one_channel_at_512_with_seven_levels():
    net = MODELS["mf_unet_hagen512"](dropout=0.2, augment_dim=0).net
    assert net.enc["512x512_conv"].weight.shape[1] == 1 and net.dec["512x512_aux_conv"].weight.shape[0] == 1
    heads = lambda res: [b.num_heads for k, b in net.enc.items() if k.startswith(f"{res}x{res}_block")]
    assert any(heads(16)) and not any(heads(32)) and "8x8_down" in net.enc and "4x4_down" not in net.enc
