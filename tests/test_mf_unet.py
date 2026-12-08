"""mf_unet's SongUNet options: unset they are py-meanflow's CIFAR-10 config exactly (CIFAR bitwise, its run id pinned in
test_sigma_estimator); set, they size the network for other images (Hagen: 1 channel)."""

import pytest
import torch

from nrfm.models.meanflow import MFUNet

CIFAR = {"img_resolution": 32, "in_channels": 3, "out_channels": 3, "channel_mult": [2, 2, 2], "num_blocks": 4,
         "attn_resolutions": [16], "model_channels": 128}


def test_defaults_are_py_meanflows_cifar_config_bitwise():
    torch.manual_seed(0)
    default = MFUNet().state_dict()
    torch.manual_seed(0)
    explicit = MFUNet(**CIFAR).state_dict()
    assert default.keys() == explicit.keys() and all(torch.equal(default[k], explicit[k]) for k in default)


def test_a_one_channel_network_of_another_size():
    torch.manual_seed(0)
    net = MFUNet(img_resolution=32, in_channels=1, out_channels=1, channel_mult=[1, 1], attn_resolutions=[16],
                 model_channels=16, num_blocks=1, augment_dim=0)
    u, v = net(torch.randn(2, 1, 32, 32), torch.rand(2), torch.rand(2))
    assert u.shape == (2, 1, 32, 32) and v is None


def test_unknown_options_are_refused():
    with pytest.raises(ValueError, match="mf_unet options"):
        MFUNet(depth=3)
