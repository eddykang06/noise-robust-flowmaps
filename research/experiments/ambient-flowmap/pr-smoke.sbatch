#!/usr/bin/env bash
# Smoke check of the sigma-estimator PR (branch sigma-estimator, worktree $PR), the only check
# run (human, 2026-12-02: speed first): its CPU tests and the config/data tests; run ids of
# configs/imf.yaml and configs/ambient_imf.yaml equal to main's (MAIN); scripts.estimate_sigma
# in both modes (300 steps, small spiral); 50 training steps without and with data.sigma_hat.
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=1
PR=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-sigma MAIN=/n/scratch/users/e/edk005/nrfm/main-parquet
T=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/pr-smoke/$SLURM_JOB_ID && mkdir -p $T
export NRFM_OUT=$T
cd $PR && echo "PR $(git log -1 --oneline); main $(git -C $MAIN log -1 --oneline)"
python -m pytest -q tests/test_sigma_estimator.py tests/test_config.py tests/test_data.py

for c in configs/imf.yaml configs/ambient_imf.yaml; do
  a=$(cd $PR && python -c "from src.config import load; print(load('$c', ['slug=x']).run_id)")
  b=$(cd $MAIN && python -c "from src.config import load; print(load('$c', ['slug=x']).run_id)")
  [ "$a" = "$b" ] && echo "run id unchanged: $c $a" || { echo "RUN ID CHANGED: $c $a vs $b"; exit 1; }
done

SMALL=(slug=smoke runs_dir=$T data.n=4000 "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}"
       train.steps=50 train.eval_every=50 metric.n_samples=256 "sampler.steps=[1]")
for u in false true; do
  python -m scripts.estimate_sigma $T/labels-$u.pt --config configs/ambient_imf.yaml "${SMALL[@]}" \
    sigma_estimator.steps=300 sigma_estimator.uncertainty=$u
done
python -m scripts.train --config configs/ambient_imf.yaml "${SMALL[@]}"
python -m scripts.train --config configs/ambient_imf.yaml "${SMALL[@]}" data.sigma_hat=$T/labels-true.pt
python - $T <<'EOF'
import json, sys
recs = [json.loads(l) for l in open(f"{sys.argv[1]}/smoke.jsonl")]
print([(r["run_id"], r["step"]) for r in recs])
assert len({r["run_id"] for r in recs if r["run_id"].startswith("ambient")}) == 2, "sigma_hat run needs its own id"
print("SMOKE OK")
EOF
