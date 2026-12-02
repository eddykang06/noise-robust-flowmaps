#!/usr/bin/env bash
# Checks the argument parsing of sigma_est.py and train_plugin.py (the bug that stopped the
# plug-in arm of 61494968): executes each script's own parser lines on the jobs' argument list
# and prints what each field received. No training. CPU, seconds.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=00:05:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
python - <<'EOF'
import argparse, re
argv = ["labels.pt", "--config", "c.yaml", "data.n=100000", "data.dim=64", "model.dim=64", "train.steps=50000",
        "train.eval_every=10000", "sampler.steps=[1, 2, 4, 8]",
        "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.25}"]
for name in ("sigma_est.py", "train_plugin.py"):
    src = open(f"research/experiments/ambient-flowmap/{name}").read()
    block = re.search(r"parser = argparse\.ArgumentParser\(\)\n(.*?)args = parser\.(\w+)\(\)", src, re.S)
    lines = "\n".join(l.strip() for l in ("parser = argparse.ArgumentParser()\n" + block.group(1)).splitlines())
    ns = {"argparse": argparse}
    exec(lines, ns)
    args = getattr(ns["parser"], block.group(2))(argv)
    print(name, block.group(2), vars(args))
    assert args.config == "c.yaml" and len(args.overrides) == 7
print("OK")
EOF
