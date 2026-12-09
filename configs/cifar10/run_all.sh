#!/usr/bin/env bash
# The CIFAR-10 campaign (configs/cifar10/README.md) on one machine: each flow-map run trains on all
# GPUs at once (torchrun, data-parallel), one run after the other, and is scored with FID-50K right
# after, in the order of ORDER (the user's). `classifier` in ORDER trains and annotates the Omni
# classifier alone on one GPU (sharing a GPU with a data-parallel run slows every rank) and builds the
# run-9/10 datasets, between the run before it and the run after it; if it fails, runs 9 and 10 are
# skipped and the others go on. `clean100_imf` (Improved MeanFlow, configs/cifar10/README.md) runs first; a
# run with a `done` line in campaign.log is skipped (no data check, no re-scoring).
#
#   bash configs/cifar10/run_all.sh            # from the repo root; rerun to resume
#   bash configs/cifar10/run_all.sh <config>...  # only these configs (by stem), in this order, e.g. a one-off variant
#
# Environment: PY (default .venv/bin/python), NGPU (default: all), NRFM_OUT (default runs/out),
# NRFM_DATA (default data/). Logs: logs/cifar10/<config>.{train,eval}.log, classifier.log and
# campaign.log. A run that fails is logged and skipped; rerunning the script resumes unfinished runs
# from their checkpoints and skips finished evaluations (a finished run only re-checks its data).
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # the nrfm package, as `pip install -e .` would
PY=${PY:-.venv/bin/python}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
export NRFM_OUT=${NRFM_OUT:-runs/out}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
LOG=logs/cifar10
mkdir -p "$LOG"
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/$LOG/.matplotlib}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/$LOG/.cache/triton}          # torch.compile caches (train.compile)
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PWD/$LOG/.cache/inductor}
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG/campaign.log"; }

ORDER=(clean100_imf clean100 clean10_gauss-std0.50_known clean10_laplace-std0.50_as-gauss clean10_uniform-std0.50_as-gauss
       classifier clean10_blur0.8_omni clean10_noblur-gauss-omnilevels_twin
       clean10_only clean10_gauss-std0.25_known clean10_gauss-std0.75_known clean10_blur0.8_naive)
[ $# -gt 0 ] && ORDER=("$@")
LAST=(clean10_blur0.8_omni clean10_noblur-gauss-omnilevels_twin)  # need the classifier's levels
CLS=configs/cifar10/classifier_blur0.8.yaml

classifier() {  # alone on GPU 0; resumes its checkpoint
  say "start classifier"
  CUDA_VISIBLE_DEVICES=0 $PY -m scripts.tools.omni_classifier train --config $CLS >> "$LOG/classifier.log" 2>&1 &&
  CUDA_VISIBLE_DEVICES=0 $PY -m scripts.tools.omni_classifier annotate --config $CLS >> "$LOG/classifier.log" 2>&1 || return 1
  for c in "${LAST[@]}"; do
    CUDA_VISIBLE_DEVICES=0 $PY -m scripts.build_dataset --config configs/cifar10/$c.yaml >> "$LOG/classifier.log" 2>&1 || return 1
  done
  say "classifier done: $(grep mean_sigma "$LOG/classifier.log" | tail -1 | cut -c1-200)"
}

run() {  # build and check the data, train on all GPUs, then FID-50K at 1, 2, 4 steps on one GPU
  local c=configs/cifar10/$1.yaml
  grep -q "done $1:" "$LOG/campaign.log" 2>/dev/null && { say "skip $1 (done)"; return; }
  say "start $1"
  CUDA_VISIBLE_DEVICES=0 $PY -m scripts.build_dataset --config $c >> "$LOG/$1.train.log" 2>&1 || { say "FAILED data $1"; return; }
  $PY -m torch.distributed.run --standalone --nproc_per_node=$NGPU -m scripts.train --config $c \
      >> "$LOG/$1.train.log" 2>&1 || { say "FAILED train $1"; return; }
  say "trained $1"
  CUDA_VISIBLE_DEVICES=0 $PY -m scripts.eval.final_eval $c >> "$LOG/$1.eval.log" 2>&1 || { say "FAILED eval $1"; return; }
  say "done $1: $(grep -E '^steps [0-9]+ omega' "$LOG/$1.eval.log" | tail -3 | cut -c1-60 | tr '\n' ';')"
}

say "campaign on $NGPU GPUs, NRFM_OUT=$NRFM_OUT: ${ORDER[*]}"
levels=ok
for c in "${ORDER[@]}"; do
  if [ "$c" = classifier ]; then
    classifier || { levels=failed; say "FAILED classifier (see $LOG/classifier.log): runs 9 and 10 skipped"; }
  elif [ "$levels" = failed ] && [[ " ${LAST[*]} " == *" $c "* ]]; then
    say "skipped $c (no levels)"
  else
    run "$c"
  fi
done
say "campaign finished"
