"""Does imfDiT mix tokens and use position? (lead, 2026-12-07, after the Hagen pilot's patch-independent samples.)
For each model: the RMS of every block's attn_scale and mlp_scale (zero at init: a block is the identity until they
grow); then, from a fixed N(0, 1) input at (t, h) = (1, 1) (one-step sampling) and (0.5, 0): perturb the centre
patch by N(0, 1) and measure the change of every output token of the u head (the raw network output: x_hat for
x-prediction), as the mean over other tokens relative to the perturbed token (and over its 4 neighbours); and the
relative change of the whole output when RoPE is the identity or the patch tokens' RoPE positions are permuted.
Models: Hagen (configs/hagen.yaml, 512 at patch 32) at init and the pilot's arm B at 20k (EMA and online); MNIST
(patch 4, whose samples look fine) at init and trained (robustness run 61621298); ImageNet latents (32 x 32 x 4,
patch 2) at init and with the official iMF-B/2 weights. Position enters only through 1-D RoPE over the token
sequence (as in the official iMF code); there is no 2-D positional grid to check.
    python token_mixing.py <hagen ckpt.pt> <mnist run dir> <iMF-B-2.pth>"""
import json
import sys

import torch

from nrfm.config import load
from nrfm.models import build

torch.manual_seed(0)


def raw(net):
    return getattr(net, "net", net)   # XPrediction wraps the imfDiT


def scales(net):
    out = {}
    for group in ("shared_blocks", "u_heads", "v_heads"):
        blocks = getattr(net, group)
        out[group] = [[round(float(b.attn_scale.pow(2).mean().sqrt()), 4), round(float(b.mlp_scale.pow(2).mean().sqrt()), 4)]
                      for b in blocks]
    return out


def tokens(net, x):
    """Per-token output vectors of the u head: [tokens, p * p * c]."""
    p, c = net.patch_size, net.out_channels
    g = x.shape[-1] // p
    return x.reshape(c, g, p, g, p).permute(1, 3, 2, 4, 0).reshape(g * g, -1)


@torch.no_grad()
def probe(net, z, t, h, y):
    n = len(z)
    args = lambda: (torch.full((n,), t), torch.full((n,), h), torch.ones(n), torch.zeros(n), torch.ones(n), y)
    base = net(z, *args())[0][0]
    p, g = net.patch_size, z.shape[-1] // net.patch_size
    i = j = g // 2
    dz = z.clone()
    dz[..., i * p:(i + 1) * p, j * p:(j + 1) * p] += torch.randn_like(dz[..., i * p:(i + 1) * p, j * p:(j + 1) * p])
    delta = (tokens(net, net(dz, *args())[0][0]) - tokens(net, base)).norm(dim=1)
    k = i * g + j
    others = torch.cat([delta[:k], delta[k + 1:]])
    near = delta[[k - 1, k + 1, k - g, k + g]]
    freqs = net.rope_freqs.clone()
    out = {"self": round(float(delta[k]), 5), "others_mean_rel": round(float(others.mean() / delta[k]), 5),
           "others_max_rel": round(float(others.max() / delta[k]), 5), "neighbours_rel": round(float(near.mean() / delta[k]), 5)}
    for name, f in (("rope_identity", torch.ones_like(freqs)),
                    ("rope_permuted", torch.cat([freqs[:net.prefix_tokens], freqs[net.prefix_tokens:][torch.randperm(g * g)]]))):
        net.rope_freqs = f
        out[name] = round(float((net(z, *args())[0][0] - base).norm() / base.norm()), 5)
        net.rope_freqs = freqs
    return out


def report(name, cfg, state=None):
    net = build(cfg.model)
    if state is not None:
        missing, unexpected = net.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith("v_heads.") for k in missing), (missing, unexpected)
    net = raw(net).eval()
    z = torch.randn(1, cfg.model["in_channels"], cfg.model["input_size"], cfg.model["input_size"])
    y = torch.tensor([cfg.model["num_classes"]])   # the null class (unconditional runs have only it)
    r = {"patch_dim": net.patch_size ** 2 * net.out_channels, "hidden": net.hidden_size, "tokens": net.x_embedder.num_patches,
         "scales_rms": scales(net), "t1_h1": probe(net, z, 1.0, 1.0, y), "t0.5_h0": probe(net, z, 0.5, 0.0, y)}
    print(name, json.dumps(r), flush=True)
    return r


def main(hagen_ckpt, mnist_run, imf_pth):
    hagen, imnet = load("configs/hagen.yaml", ["slug=test"]), load("configs/imagenet.yaml", ["slug=test"])
    mnist = load(f"{mnist_run}/config.yaml", ["slug=test"])
    hagen_state = torch.load(hagen_ckpt, map_location="cpu")
    official = {k.removeprefix("net."): v for k, v in torch.load(imf_pth, map_location="cpu").items()}   # as import_imf
    out = {"hagen_init": report("hagen_init", hagen),
           "hagen_B20k_ema": report("hagen_B20k_ema", hagen, hagen_state["ema"]),
           "hagen_B20k_net": report("hagen_B20k_net", hagen, hagen_state["net"]),
           "mnist_init": report("mnist_init", mnist),
           "mnist_trained_ema": report("mnist_trained_ema", mnist, torch.load(f"{mnist_run}/ckpt.pt", map_location="cpu")["ema"]),
           "imagenet_init": report("imagenet_init", imnet),
           "imagenet_official": report("imagenet_official", imnet, official)}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
