"""The spectral FINAL metric (main's PR branch) on the sweep's saved 1,024-sample sets against the lead's values
(spec2.json: runs 2 and 3, NFE 1/2/4/8, seeds 42-44), with the reference from hagen.final_reference (all kept clean
test tiles); prints each set's two values and the largest absolute difference.
    python spectral_check.py <sweep out dir> <spec2.json>"""
import hashlib
import json
import sys
from pathlib import Path

import torch

from nrfm.config import Config, load
from nrfm.datasets import hagen
from nrfm.metrics import FINAL

out, lead = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
ref = hagen.final_reference(load("configs/hagen.yaml", ["slug=check", "seed=42"]))
diffs = []
for want in lead["sets"]:
    run_dir = next((out / f"run{want['run']}" / f"sweep-{want['run']}").iterdir())
    records = [json.loads(line) for line in (out / f"run{want['run']}" / "runs" / f"sweep-{want['run']}.jsonl").open()]
    setting = next(r["setting"] for r in records if r.get("kind") == "final_eval" and r["setting"]["n_samples"] == 1024
                   and r["setting"]["steps"] == want["steps"] and r["setting"]["seed"] == want["seed"])
    saved = run_dir / "final_eval" / (hashlib.sha1(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:12] + ".pt")
    got = FINAL["spectral"](None, None, None, None, ref, torch.load(saved))["spectral"]
    diffs.append(abs(got - want["spec"]))
    print(want["run"], want["steps"], want["seed"], f"{got:.10f} {want['spec']:.10f} diff {diffs[-1]:.2e}", flush=True)
print(json.dumps({"sets": len(diffs), "max_abs_diff": max(diffs)}), flush=True)
