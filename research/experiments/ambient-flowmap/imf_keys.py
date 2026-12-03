"""PR B: map the official iMF-B/2 PyTorch checkpoint onto our imfDiT_B_2: keys and shapes on both sides,
then a strict load after stripping the `net.` prefix. Usage: python imf_keys.py <iMF-B-2.pth> (PR tree)."""
import sys

import torch

from src.config import kwargs, load
from src.models import MODELS

sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("top-level", type(sd).__name__, len(sd), "entries; non-tensors:", {k: type(v).__name__ for k, v in sd.items() if not torch.is_tensor(v)})
cfg = load("configs/imagenet.yaml", ["slug=x"])
net = MODELS[cfg.model["name"]](**kwargs(cfg.model))
ours = net.state_dict()
theirs = {k.removeprefix("net."): v for k, v in sd.items() if torch.is_tensor(v)}
print(f"ours {len(ours)} tensors, {sum(v.numel() for v in ours.values())/1e6:.2f}M; theirs {len(theirs)}, {sum(v.numel() for v in theirs.values())/1e6:.2f}M")
print("only ours:", sorted(set(ours) - set(theirs))[:20])
print("only theirs:", sorted(set(theirs) - set(ours))[:20])
print("shape mismatches:", [(k, tuple(ours[k].shape), tuple(theirs[k].shape)) for k in set(ours) & set(theirs) if ours[k].shape != theirs[k].shape][:20])
print("dtypes:", sorted({str(v.dtype) for v in theirs.values()}))
missing, unexpected = net.load_state_dict(theirs, strict=False)
print("strict load ok" if not missing and not unexpected else f"missing {missing[:10]} unexpected {unexpected[:10]}")
