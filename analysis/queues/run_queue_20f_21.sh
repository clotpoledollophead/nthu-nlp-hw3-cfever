#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Queue: wait for submission 20e to finish -> then run 20f on GPU 0 and 21 on GPU 1 in parallel.
# Notebooks run headless (nbconvert --inplace), so their outputs are saved into the notebook files.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_queue_20f_21.sh > analysis/queue_20f_21.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=nlp-hw3/bin/python
START=$(date +%s)
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
gpu_free() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null)" -lt 2000 ] 2>/dev/null; }
run_nb() {   # $1 = GPU, $2 = notebook
  log "start $2 on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 "$2"
  local status=$?
  log "finished $2 (exit $status)"
  return $status
}

DIAG_20E=bert_student_output/submission-20e-dev-diagnostics.json
log "queue started; waiting for submission 20e to finish ($DIAG_20E written after $(date -d @$START '+%H:%M'))"
until [ -f "$DIAG_20E" ] && [ "$(stat -c %Y "$DIAG_20E")" -ge "$START" ]; do sleep 60; done
log "submission 20e finished"
sleep 60   # let the last cell finish writing
# The finished 20e kernel (VS Code) keeps its GPU memory; stop the Jupyter kernels that hold memory on GPU 1.
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 2>/dev/null); do
  if tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | grep -q "nlp-hw3/bin/python -m ipykernel_launcher"; then
    log "stopping finished Jupyter kernel $pid on GPU 1"; kill -TERM "$pid"
  fi
done
sleep 30

(   # 20f on GPU 0
  until gpu_free 0; do log "waiting for GPU 0 to be free"; sleep 120; done
  run_nb 0 NLP_HW3_NTHU_115065538_submission20f.ipynb
) &
(   # 21 on GPU 1, in parallel with 20f
  until gpu_free 1; do log "waiting for GPU 1 to be free (shut down the finished 20e kernel in VS Code to release its memory)"; sleep 120; done
  run_nb 1 NLP_HW3_NTHU_115065538_submission21.ipynb
) &
wait
log "queue done"
