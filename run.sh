#!/usr/bin/env bash
# Run on one 4-GPU host. The default command performs a CPU preflight only.
set -eo pipefail
umask 077
op=${1:-check}
case "$op" in train|check|full-check) ;; *) echo 'Use check, full-check or train' >&2; exit 2 ;; esac
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base"
export PYTHONPATH="$base${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
py="${NAV2_PYTHON:-python3}"
data="$(cd "${NAV2_DATA:?Set NAV2_DATA to the unpacked HF snapshot}" && pwd)"
work="$base/runs/no_history"
if [[ "$op" == full-check ]]; then
    exec "$py" -Bu check.py --data "$data" --full
fi
"$py" -Bu check.py --data "$data"
if [[ "$op" != train ]]; then exit 0; fi
export EGG_MODEL="$(cd "${NAV2_MODEL:-${EGG_MODEL:?Set NAV2_MODEL}}" && pwd)"
test -s "$EGG_MODEL/config.json"
test -x "${NAV2_SIM_PYTHON:?Supply a Habitat Python executable}"
test -d "${NAV2_EVAL_SCENES:?Supply the parent directory of the evaluation scene paths}"
export NAV2_EVAL_SCENES="$(cd "$NAV2_EVAL_SCENES" && pwd)"
export NAV2_EVAL_EPISODES="$data/panel_val.json.gz" NAV2_SIM_CONFIG="$base/vln_r2r.yaml"
export NAV2_SIM_PYTHON NAV2_SIM_PYTHONPATH="${NAV2_SIM_PYTHONPATH:-}"
export NAV2_SIM_LD_LIBRARY_PATH="${NAV2_SIM_LD_LIBRARY_PATH:-${LD_LIBRARY_PATH:-}}"
export EGL_PLATFORM=surfaceless __GLX_VENDOR_LIBRARY_NAME=nvidia WORKERS_PER_GPU=1
mkdir -p "$work/logs" "$work/published"
cd "$work"
exec 9>>run.lock
flock -n 9 || exit 11
"$py" -B -c 'import torch; assert torch.cuda.device_count()==4'
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<128 {n++} END{exit(n==4?0:1)}' || { echo GPU_BUSY; exit 12; }
echo $$ >run.pid
trap 'ret=$?; echo "$ret" >exit.code' EXIT
watcher=
for step in 200 2268; do
    ck="$work/published/update-$step.pt"
    if ! test -s "$ck"; then
        if [[ "$step" == 2268 ]]; then
            "$py" -Bu "$base/eval_schedule.py" watch 9>&- >>logs/eval_schedule.log 2>&1 &
            watcher=$!
        fi
        "$py" -Bu -m torch.distributed.run --standalone --nproc-per-node=4 "$base/train.py" \
            --data "$data" --work "$work" --model "$EGG_MODEL" --workers 5 --until "$step" 2>&1 | tee -a logs/train.log
    fi
    test -s "$ck"
    if [[ "$step" == 2268 ]]; then
        if [[ -n "$watcher" ]]; then wait "$watcher" || echo 'Checking remaining evaluations'; fi
        "$py" -Bu "$base/eval_schedule.py" drain 2>&1 | tee -a logs/eval_schedule.log
        test -s COMPLETE.json
    fi
    "$py" -B - "$step" <<'PY'
from eval_schedule import check_metrics, read, Path
from dataset import BASE, OVERLAY
from model import POLICY
import sys
cfg=read(Path("config.json"))
assert cfg["policy"]==POLICY and cfg["history"]=="none" and cfg['overlay']==OVERLAY and cfg['manifest']==BASE
assert cfg['heat_rows']==608710 and cfg['global_batch']==320
check_metrics(Path.cwd(),cfg,int(sys.argv[1]))
PY
    "$py" -Bu "$base/eval128.py" --checkpoint "$ck" --update "$step" --out "$work/eval-$step" 2>&1 | tee -a "logs/eval$step.log"
    test -s "eval-$step/summary.json"
done
