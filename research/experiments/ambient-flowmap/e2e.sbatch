#!/usr/bin/env bash
# End-to-end check of the sigma pipeline on main (brief, eddy, 2026-12-03), no code changes: spiral
# D = 64, n = 100k, 50% clean, sigma^2 ~ U[0, 1], seed 42. scripts.estimate_sigma at the config
# defaults (stop step, noisy-point RMS), then oracle (true sigma) and plug-in (data.sigma_hat)
# ambient iMF, 5k updates each in parallel, evaluated at 5k with W2 at 1, 2, 4, 8 steps. Pass:
# no errors, labels accepted, distinct run ids, plug-in W2 within 10% of oracle at 2 and 8 steps.
# Sized from 61614603 (two converged fits: 2 min 17 s, 0.9 GB) and 61494968 (two 50k arms: 2.1 GB).
#   DESC=... interns/bin/submit <this>
#SBATCH --partition=gpu_requeue,gpu_quad,gpu
#SBATCH --qos=gpuquad_qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=3G
#SBATCH --time=00:45:00
#SBATCH --mail-type=BEGIN,END
#SBATCH --output=/n/scratch/users/e/edk005/nrfm/slurm/%x-%j.out
set -euo pipefail
export PATH="$HOME/.conda/envs/nrfm/bin:$PATH"
export OMP_NUM_THREADS=1
MAIN=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/main-e2e
OUT=/n/scratch/users/e/edk005/nrfm/ambient-flowmap/e2e/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_OUT=$OUT
nvidia-smi --query-gpu=name --format=csv,noheader
cd $MAIN && echo "main $(git log -1 --oneline)"
COMMON=(slug=e2e runs_dir=$OUT data.n=100000 data.dim=64 model.dim=64
        "corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}")
TRAIN=(train.steps=5000 train.eval_every=5000 "sampler.steps=[1, 2, 4, 8]")
python -m scripts.estimate_sigma $OUT/labels.pt --config configs/ambient_imf.yaml "${COMMON[@]}"
python -m scripts.train --config configs/ambient_imf.yaml "${COMMON[@]}" "${TRAIN[@]}" > $OUT/oracle.log 2>&1 & p1=$!
python -m scripts.train --config configs/ambient_imf.yaml "${COMMON[@]}" "${TRAIN[@]}" data.sigma_hat=$OUT/labels.pt > $OUT/plugin.log 2>&1 & p2=$!
status=0; for p in $p1 $p2; do wait $p || status=1; done
(( status == 0 )) || { tail -5 $OUT/oracle.log $OUT/plugin.log; exit 1; }
python - $OUT <<'PY'
import json, sys
recs = [json.loads(l) for l in open(f"{sys.argv[1]}/e2e.jsonl")]
est = next(r for r in recs if r["run_id"].startswith("sigma-est"))
v = est["metrics"]["validation"]
print(f"estimator: stop step {v['stop_step']} (hit_max {v['hit_max']}), validation RMS {v['rms_log_err']:.4f}, "
      f"noisy-point RMS {est['metrics']['noisy']['rms_log_err']:.4f} (theory 0.090)")
runs = {("plugin" if r["config"]["data"].get("sigma_hat") else "oracle"): r for r in recs if r["run_id"].startswith("ambient")}
o, p = runs["oracle"], runs["plugin"]
print(f"run ids: oracle {o['run_id']}, plug-in {p['run_id']} ({'distinct' if o['run_id'] != p['run_id'] else 'SAME'})")
ok = o["run_id"] != p["run_id"]
for k in (1, 2, 4, 8):
    a, b = o["metrics"][f"wasserstein2_full@{k}"], p["metrics"][f"wasserstein2_full@{k}"]
    rel = (b - a) / a
    line = f"W2 64-D @{k}: oracle {a:.4f}, plug-in {b:.4f} ({rel:+.1%})"
    if k in (2, 8):
        ok &= abs(rel) <= 0.10
        line += "  [bar: within 10%]"
    print(line)
print("PASS" if ok else "FAIL")
PY
