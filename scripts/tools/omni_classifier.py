"""Train the Ambient Omni noise-level classifier and annotate the corrupted samples (src/nrfm/omni_classifier.py).

    python -m scripts.tools.omni_classifier train --config <cfg.yaml> [key=value ...]
    python -m scripts.tools.omni_classifier annotate --config <cfg.yaml> [key=value ...]

The config's data, corruption and seed give the training set (clean vs corrupted samples, as a
flow-map run with the same sections would see it); its `model` section the flow map whose first half
the classifier is; `train` the optimizer (Adam with the flow map's lr and adam_b2);
`objective` the time distribution; `classifier` the rest:

    images      samples seen in training (steps = ceil(images / batch))
    batch       samples per step, half clean and half corrupted
    warmup_steps  linear warm-up of the lr, in classifier steps (the flow map's lr and adam_b2 otherwise)
    ema         EMA decay of the weights; the EMA classifier annotates
    log_every   steps between log lines and checkpoints
    annotate    threshold, draws, t_step, t_max, batch, seed, and `levels`: the output file under the
                data root that flow-map configs read (corruption op `additive` with `levels`)

`train` writes <out_root>/<slug>/<classifier id>/ckpt.pt and resumes from it; `annotate` writes the
levels file {sigma, t, crossed, noisy, prob_last, fingerprint, ...} for the whole training set (0 for
clean samples), a histogram figure and a summary next to it, and appends a record to the runs file.
"""

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from nrfm.config import REPO, Config, load
from nrfm.datasets import root, sha256
from nrfm.omni_classifier import (Classifier, accuracy_by_t, annotate_levels, draw_batch, grid, pools, step_loss,
                                 summary, to_sigma)
from nrfm.sigma_estimator import fingerprint
from nrfm.training import build_dataset, build_optimizer, git_state, update_ema


def classifier_id(cfg: Config) -> str:
    """Deterministic in what training the classifier reads (not the annotation settings)."""
    content = {"seed": cfg.seed, "data": cfg.data, "corruption": cfg.corruption, "model": cfg.model,
               "objective": cfg.objective, "train": cfg.train,
               "classifier": {k: v for k, v in cfg.classifier.items() if k != "annotate"}}
    return "omni-classifier-s{}-{}".format(cfg.seed, hashlib.sha1(json.dumps(content, sort_keys=True).encode()).hexdigest()[:8])


def append(cfg: Config, record: dict):
    runs_file = REPO / cfg.runs_dir / f"{cfg.slug}.jsonl"
    runs_file.parent.mkdir(parents=True, exist_ok=True)
    with open(runs_file, "a") as f:
        f.write(json.dumps(record) + "\n")


def precision(cfg: Config):
    """The flow map's TF32 setting (train.precision: tf32), which src/nrfm/data.py turns off by default."""
    if cfg.train.get("precision") == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def train(cfg: Config, device="cuda"):
    precision(cfg)
    c, run_dir = cfg.classifier, REPO / cfg.out_root / cfg.slug / classifier_id(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    data = build_dataset(cfg)
    clean, corrupted = pools(data)
    net = Classifier(cfg.model).to(device)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt, sched = build_optimizer(net, {**cfg.train, "warmup_steps": c["warmup_steps"]})
    gen, step, steps = torch.Generator().manual_seed(cfg.seed), 0, math.ceil(c["images"] / c["batch"])
    ckpt = run_dir / "ckpt.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        for name, obj in (("net", net), ("ema", ema), ("opt", opt), ("sched", sched)):
            obj.load_state_dict(state[name])
        step = state["step"]
        gen.set_state(state["gen"].cpu())
        torch.cuda.set_rng_state(state["rng"].cpu())
        print(f"resumed {run_dir} at step {step}")
    print(f"classifier {run_dir}: {len(clean)} clean, {len(corrupted)} corrupted, {steps} steps of {c['batch']}", flush=True)
    start, logs = time.time(), []
    while step < steps:
        x, label = draw_batch(data, clean, corrupted, c["batch"], gen, device)
        loss, logit, t = step_loss(net, x, label, cfg.objective)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        update_ema(ema, net, c["ema"])
        step += 1
        logs.append({"loss": loss.item(), **accuracy_by_t(logit.detach(), label, t)})
        if step % c["log_every"] == 0 or step == steps:
            mean = {k: sum(r[k] for r in logs if k in r) / max(1, sum(k in r for r in logs)) for k in logs[-1]}
            print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in mean.items()), flush=True)
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "gen": gen.get_state(),
                        "rng": torch.cuda.get_rng_state()}, ckpt)
            append(cfg, {"kind": "omni_classifier", "run_id": classifier_id(cfg), "slug": cfg.slug, **git_state(),
                         "seed": cfg.seed, "step": step, "images": step * c["batch"],
                         "wall_clock_s": round(time.time() - start, 1), "metrics": mean, "config": asdict(cfg)})
            logs = []


def annotate(cfg: Config, device="cuda"):
    precision(cfg)
    a, run_dir = cfg.classifier["annotate"], REPO / cfg.out_root / cfg.slug / classifier_id(cfg)
    ckpt = run_dir / "ckpt.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"no classifier at {ckpt}: run `train` with this config first")
    net = Classifier(cfg.model).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device)["ema"])
    net.eval()
    data = build_dataset(cfg)
    clean, corrupted = pools(data)
    ts = grid(a)
    start = time.time()
    t, crossed, last = annotate_levels(net, data.x[corrupted], ts, a["draws"], a["threshold"], a["batch"],
                                       torch.Generator(device).manual_seed(a["seed"]), device)
    sigma_c = to_sigma(t)
    n = len(data)
    noisy = torch.zeros(n, dtype=torch.bool)
    noisy[corrupted] = True
    full = lambda v, fill: torch.full((n,), fill, dtype=v.dtype).index_put_((corrupted,), v)
    out = root() / a["levels"]
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = summary(sigma_c, crossed)
    torch.save({"sigma": full(sigma_c, 0.0), "t": full(t, 0.0), "crossed": full(crossed, True), "noisy": noisy,
                "prob_last": full(last, 0.0), "fingerprint": fingerprint(cfg), "split": cfg.corruption.get("split"),
                "classifier": {"ckpt": str(ckpt), "sha256": sha256(ckpt), "id": classifier_id(cfg)},
                "annotate": a, "grid": {"first": ts[0].item(), "last": ts[-1].item(), "n": len(ts)},
                "max_sigma": to_sigma(ts[-1:]).item()}, out)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(sigma_c[torch.isfinite(sigma_c)].numpy(), bins=60)
    ax.axvline(stats["mean_sigma"], color="k", linestyle="--", label=f"mean {stats['mean_sigma']:.2f}")
    ax.set(xlabel="assigned sigma", ylabel="corrupted samples",
           title=f"{cfg.slug}: {stats['n_never_crossed']} never crossed {a['threshold']}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=120)
    plt.close(fig)
    out.with_suffix(".json").write_text(json.dumps({**stats, "levels": a["levels"], "classifier": str(ckpt)}, indent=1))
    append(cfg, {"kind": "omni_annotation", "run_id": classifier_id(cfg), "slug": cfg.slug, **git_state(),
                 "seed": cfg.seed, "levels": a["levels"], "wall_clock_s": round(time.time() - start, 1),
                 "metrics": stats, "config": asdict(cfg)})
    print(json.dumps({k: v for k, v in stats.items() if k != "histogram"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "annotate"])
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="dotted key=value, e.g. classifier.images=100000")
    args = parser.parse_intermixed_args()
    cfg = load(args.config, args.overrides)
    if cfg.classifier is None:
        parser.error(f"{args.config} has no classifier section")
    {"train": train, "annotate": annotate}[args.stage](cfg)
