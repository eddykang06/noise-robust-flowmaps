#!/usr/bin/env bash
# Items 2 and 3 of "verify and harden the sigma estimator on main" (brief), 50% clean, sigma^2 ~
# U[0, 1], n = 100k, seed 42, 20k estimator steps:
#  2. main's scripts.estimate_sigma (PR head, prior log_uniform: the branch's) and the branch's
#     sigma_est.py, D = 64, uncertainty on: sigma_hat and s compared bitwise (compare_labels.py).
#  3. main's estimator with the default prior (flow_schedule, item 7) at D = 64 and D = 8, both
#     modes: RMS log-sigma error on the noisy points and coverage, from the runs-file records
#     (bars: RMS <= 1.1/sqrt(2(D-2)); coverage 96-99%).
# Sized from the robustness job 61500675 (seven 20k fits in 5 min).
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
S=/n/scratch/users/e/edk005/nrfm PR=$S/ambient-flowmap/pr-harden BR=$SLURM_SUBMIT_DIR
OUT=$S/ambient-flowmap/harden-estimator/$SLURM_JOB_ID && mkdir -p $OUT
export NRFM_OUT=$OUT
D=$BR/research/experiments/ambient-flowmap
CORR="corruption={name: gaussian_uniform_var, var_max: 1.0, clean_frac: 0.5}"
nvidia-smi --query-gpu=name --format=csv,noheader
echo "PR $(git -C $PR log -1 --oneline); branch $(git -C $BR log -1 --oneline)"

cd $PR
python -m scripts.estimate_sigma $OUT/main-lu-d64.pt --config configs/ambient_imf.yaml slug=harden-lu runs_dir=$OUT \
  data.n=100000 data.dim=64 model.dim=64 "$CORR" sigma_estimator.prior=log_uniform sigma_estimator.uncertainty=true
for dim in 64 8; do
  for u in false true; do
    python -m scripts.estimate_sigma $OUT/main-d$dim-$u.pt --config configs/ambient_imf.yaml slug=harden runs_dir=$OUT \
      data.n=100000 data.dim=$dim model.dim=$dim "$CORR" sigma_estimator.uncertainty=$u
  done
done
cd $BR && PYTHONPATH=$BR python $D/sigma_est.py $OUT/branch-d64.pt --config $D/spiral-ambient.yaml \
  slug=harden runs_dir=$OUT data.n=100000 data.dim=64 model.dim=64 "$CORR"
python $D/compare_labels.py $OUT/main-lu-d64.pt $OUT/branch-d64.pt
python - $OUT <<'PY'
import json, sys
for r in map(json.loads, open(f"{sys.argv[1]}/harden.jsonl")):
    c = r["config"]
    if "sigma_estimator" not in c:
        continue
    d, u, m = c["data"]["dim"], c["sigma_estimator"]["uncertainty"], r["metrics"]["noisy"]
    bound = 1.1 / (2 * (d - 2)) ** 0.5
    rms_ok = m["rms_log_err"] <= bound
    cov = m.get("covered")
    cov_ok = cov is None or 0.96 <= cov <= 0.99
    print(f"D={d} uncertainty={u}: RMS {m['rms_log_err']:.4f} (bar <= {bound:.3f}: {'pass' if rms_ok else 'FAIL'})"
          + ("" if cov is None else f", coverage {cov:.4f} (bar 0.96-0.99: {'pass' if cov_ok else 'FAIL'})"))
PY
