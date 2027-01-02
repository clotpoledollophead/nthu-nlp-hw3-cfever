#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 37c part B: train groups x and y (train + dev) on a second GPU while the main 37c notebook trains h, p, w on the other.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_37c_partB.sh 1 > analysis/queue_37c_partB.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
G=$1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
PY=nlp-hw3/bin/python; JUP=nlp-hw3/bin/jupyter
rm -f analysis/.37c_partB_failed
until mkdir "analysis/.gpu$G.lock" 2>/dev/null; do sleep 60; done
trap 'rmdir analysis/.gpu$G.lock 2>/dev/null' EXIT
$PY analysis/notebook_builders/build_nb37c.py --part B --force --out _smoke_nb37c_partB.ipynb > /dev/null
log "start 37c part B (x, y) on GPU $G"
if SUB37C_PART=B CUDA_VISIBLE_DEVICES=$G $JUP nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
     --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb37c_partB.ipynb --output analysis/queue_37c_partB_result.ipynb; then
  log "finished 37c part B (exit 0)"
else
  touch analysis/.37c_partB_failed
  log "37c part B FAILED (see analysis/queue_37c_partB_result.ipynb); the main notebook will train x and y itself"
fi
