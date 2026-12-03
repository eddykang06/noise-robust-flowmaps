"""Item 1 of "verify and harden" (brief): compares 2k-step training across code trees bitwise.

    python bitwise_train.py <out> <tree name> ...   # after each tree trained into <out>/<name>

For every run (same run id in each tree): checkpoint tensors (net, ema, optimizer state), the
step and the runs-file metrics must be identical; prints one line per run and a verdict.
"""

import json
import sys
from pathlib import Path

import torch

out, names = Path(sys.argv[1]), sys.argv[2:]


def flat(x, prefix=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{prefix}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat(v, f"{prefix}/{i}")
    else:
        yield prefix, x


def metrics(tree):
    recs = [json.loads(l) for l in (out / tree / "bw.jsonl").read_text().splitlines()]
    return {(r["run_id"], r["step"]): r["metrics"] for r in recs}


ok = True
base, ref = names[0], metrics(names[0])
runs = sorted(p.name for p in (out / base / "runs" / "bw").iterdir())
for other in names[1:]:
    m = metrics(other)
    same_metrics = m == ref
    for run in runs:
        a = torch.load(out / base / "runs" / "bw" / run / "ckpt.pt", map_location="cpu")
        b = torch.load(out / other / "runs" / "bw" / run / "ckpt.pt", map_location="cpu")
        fa, fb = dict(flat({k: a[k] for k in ("net", "ema", "opt", "step")})), dict(flat({k: b[k] for k in ("net", "ema", "opt", "step")}))
        same = fa.keys() == fb.keys() and all(
            torch.equal(fa[k], fb[k]) if torch.is_tensor(fa[k]) else fa[k] == fb[k] for k in fa)
        ok &= same
        print(f"{base} vs {other} {run}: checkpoint {'identical' if same else 'DIFFERS'}")
    ok &= same_metrics
    print(f"{base} vs {other}: runs-file metrics {'identical' if same_metrics else 'DIFFER'} ({len(m)} records)")
print("ALL BITWISE IDENTICAL" if ok else "NOT IDENTICAL")
