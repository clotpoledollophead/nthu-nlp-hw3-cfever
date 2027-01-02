#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Run submission 22f after 22d has finished, on the first free GPU (part 1 inference; part 2 on CPU).
# Usage (from the project root):  setsid nohup bash analysis/queues/run_22f.sh > analysis/queue_22f.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
free_now() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null); [ -n "$m" ] && [ "$m" -lt 2000 ]; }
log "waiting for 22d"
until grep -q "finished NLP_HW3_NTHU_115065538_submission22d.ipynb" analysis/queue_22d.log 2>/dev/null; do sleep 120; done
G=""
while [ -z "$G" ]; do
  for g in 1 0; do if free_now "$g"; then sleep 60; free_now "$g" && { G=$g; break; }; fi; done
  [ -z "$G" ] && sleep 120
done
log "start NLP_HW3_NTHU_115065538_submission22f.ipynb on GPU $G"
CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission22f.ipynb
log "finished NLP_HW3_NTHU_115065538_submission22f.ipynb (exit $?)"
log "queue done"
