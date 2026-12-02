#!/usr/bin/env bash
# Unknown-sigma quick pass (brief, eddy 847819b / ac0270e), seed 42, one GPU: the spiral in
# D = 64, n = 100k, 25% clean, sigma^2 ~ U[0, 1] per noisy point. The oracle (ambient iMF, true
# sigma) and naive (iMF, noisy as clean) arms start at once; the sigma estimator (sigma_est.py)
# trains alongside, then the plug-in arm (ambient iMF, sigma := sigma_hat) starts. 50k updates,
# evaluated every 10k, W2 at 1, 2, 4 and 8 steps; then five sampling seeds per arm (as resample.sbatch).
# Requeue-safe: runs resume from their checkpoints and the labels file is reused.
# Sized from 60027106 (four 100k runs in parallel: 1 h 54 min, peak 4.06 GB) and 60274565
# (one 100k arm at n = 100k: 1 h 57 min, 1.06 GB): three 50k arms ~1 h + estimator + rescoring.
#   DESC=... interns/bin/submit research/experiments/ambient-flowmap/sigma-quick.sbatch
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=5G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export NRFM_OUT=/n/scratch/users/e/edk005/nrfm
export OMP_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=$PWD
D=research/experiments/ambient-flowmap
OUT=$NRFM_OUT/ambient-flowmap
LOGS=$OUT/logs/$SLURM_JOB_ID && mkdir -p "$LOGS"
LABELS=$OUT/sigma-est/s42-d64-n100k-c25-var1.pt
COMMON=(data.n=100000 data.dim=64 model.dim=64 train.steps=50000 train.eval_every=10000
        "sampler.steps=[1, 2, 4, 8]" "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.25}")
nvidia-smi --query-gpu=name --format=csv,noheader
echo "$(git rev-parse --short HEAD); logs in $LOGS"

python -m scripts.train --config $D/spiral-ambient.yaml "${COMMON[@]}" > $LOGS/oracle.log 2>&1 & p1=$!
python -m scripts.train --config $D/spiral-imf.yaml "${COMMON[@]}" > $LOGS/naive.log 2>&1 & p2=$!
{ python $D/sigma_est.py $LABELS --config $D/spiral-ambient.yaml "${COMMON[@]}" \
  && python $D/train_plugin.py $LABELS --config $D/spiral-ambient.yaml "${COMMON[@]}"; } > $LOGS/plugin.log 2>&1 & p3=$!
status=0
for p in $p1 $p2 $p3; do wait $p || status=1; done
grep -h '^{' $LOGS/plugin.log || true
(( status == 0 )) || { echo "an arm failed; see $LOGS"; exit 1; }

# Five sampling seeds per arm, at 1, 2, 4 and 8 steps.
python - "$NRFM_OUT" "$LOGS/resample.jsonl" "${COMMON[@]}" <<'EOF'
import json, sys
from dataclasses import replace
from pathlib import Path
from src.config import load
from src.training import load_run, reference, samples, score

out, path, common = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
d = "research/experiments/ambient-flowmap"
runs = {"oracle": load(f"{d}/spiral-ambient.yaml", common), "naive": load(f"{d}/spiral-imf.yaml", common)}
labels = f"{out}/ambient-flowmap/sigma-est/s42-d64-n100k-c25-var1.pt"
runs["plugin"] = replace(runs["oracle"], data={**runs["oracle"].data, "sigma_hat": labels})
with open(path, "w") as f:
    for arm, cfg in runs.items():
        _, net = load_run(out / cfg.slug / cfg.run_id)
        for seed in range(1, 6):
            c = replace(cfg, seed=seed)
            ref = reference(c).to("cuda")
            row = {"arm": arm, "run": cfg.run_id, "sample_seed": seed, **score(c, samples(net, c, ref), ref)}
            f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
EOF
