"""Final-eval PR: robustness (brief bar 4) and check 3 (spiral and MNIST end to end), on the GPU.
Trains a short spiral and MNIST run (2k updates) and writes an untrained ImageNet imfDiT-B/2 run
directory; for each, final_eval into runs file a, into b (same seed: identical scores required),
into c with another sampler batch size (|diff| <= 1e-3 max(1, |value|) required, i.e. floating
point only), and into a again (nothing may be appended). Checks exact class balance and that each
record names the checkpoint step, reference provenance and evaluator settings.
Usage: python robustness.py <out dir>   (run from the PR tree, NRFM_DATA set)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from scripts.final_eval import final_eval, labels
from src.config import kwargs, load
from src.models import MODELS
from src.training import train

out = Path(sys.argv[1])
TRAIN = ["train.steps=2000", "train.eval_every=2000"]
CASES = [("spiral", "configs/imf.yaml", TRAIN, [], "sampler.batch=512"),
         ("mnist", "configs/mnist.yaml", TRAIN, [], "sampler.batch=250"),
         ("imagenet", "configs/imagenet.yaml", None,
          ["final_eval.n_samples=2000", "final_eval.steps=[1]", "final_eval.omega=[1.0, 4.0]"], "sampler.batch=100")]
status = 0


def check(name, ok, detail=""):
    global status
    status |= not ok
    print(f"{name}: {'PASS' if ok else 'FAIL'} {detail}", flush=True)


def records(runs):
    return [json.loads(line) for line in (runs / f"{slug}.jsonl").read_text().splitlines() if '"final_eval"' in line]


for slug, config, train_args, extra, batch in CASES:
    cfg = load(config, [f"slug={slug}", f"out_root={out}", f"runs_dir={out}/train"] + (train_args or []))
    run_dir = out / slug / cfg.run_id
    if train_args:
        train(cfg)
    else:  # untrained network at step 0: exercises sampling, decoding and the reference, not quality
        run_dir.mkdir(parents=True)
        torch.manual_seed(0)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg)))
        torch.save({"ema": MODELS[cfg.model["name"]](**kwargs(cfg.model)).state_dict(), "step": 0}, run_dir / "ckpt.pt")
    for runs, more in [("a", []), ("b", []), ("c", [batch]), ("a", [])]:
        final_eval(run_dir, [*extra, f"runs_dir={out}/{runs}", *more])
    a, b, c = (records(out / runs) for runs in "abc")
    for r in a:
        print(slug, r["setting"]["steps"], r["setting"]["omega"], json.dumps(r["metrics"]))
    n_settings = len(cfg.final_eval["steps"]) * len(cfg.final_eval["omega"]) if not extra else 2
    check(f"{slug} no duplicates on rerun", len(a) == n_settings, f"({len(a)} records, {n_settings} settings)")
    check(f"{slug} same seed, identical scores", [r["metrics"] for r in a] == [r["metrics"] for r in b])
    diffs = {f"{ra['setting']['steps']}_w{ra['setting']['omega']}/{k}": abs(ra["metrics"][k] - rc["metrics"][k])
             / max(1, abs(ra["metrics"][k])) for ra, rc in zip(a, c) for k in ra["metrics"]}
    worst = max(diffs.values())
    check(f"{slug} batch-size invariant ({batch})", worst <= 1e-3, f"(max scaled diff {worst:.2e}; {json.dumps(diffs)})")
    check(f"{slug} provenance", all(r["checkpoint_step"] >= 0 and r["reference"] and r["evaluator"]["metrics"]
                                    and r["git"] for r in a), json.dumps({k: a[0][k] for k in ("checkpoint_step", "reference", "evaluator")}))
    y = labels(load(config, ["slug=x"]), load(config, ["slug=x"]).final_eval["n_samples"])
    if y is not None:
        counts = y.bincount()
        check(f"{slug} class balance at n_samples {len(y)}", bool((counts == counts[0]).all()), f"({counts[0].item()} per class)")
print("bar 4 / check 3:", "FAIL" if status else "PASS")
sys.exit(status)
