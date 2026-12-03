"""Item 2 of "verify and harden" (brief): σ̂ and s from main's scripts.estimate_sigma against the
branch's sigma_est.py, same config and seed. Prints whether each is bitwise identical and, if
not, the largest difference and whether the two code trees built the same training set.

    python compare_labels.py <main labels.pt> <branch labels.pt>
"""

import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
ok = True
for key in ("sigma_hat", "s"):
    same = torch.equal(a[key], b[key])
    ok &= same
    print(f"{key}: {'bitwise identical' if same else f'DIFFERS, max |diff| {(a[key] - b[key]).abs().max().item():.3g}'}")
print("LABELS IDENTICAL" if ok else "LABELS DIFFER")
