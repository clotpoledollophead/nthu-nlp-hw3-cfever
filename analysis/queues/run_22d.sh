#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Run submission 22d (CPU only, cached probabilities) after 22b and 22c have both finished.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_22d.sh > analysis/queue_22d.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "waiting for 22b and 22c"
until grep -q "finished NLP_HW3_NTHU_115065538_submission22b.ipynb" analysis/queue_22b.log 2>/dev/null \
   && grep -qE "finished NLP_HW3_NTHU_115065538_submission22c.ipynb|22c not run" analysis/queue_22c.log 2>/dev/null; do sleep 120; done
log "start NLP_HW3_NTHU_115065538_submission22d.ipynb (CPU)"
CUDA_VISIBLE_DEVICES="" nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission22d.ipynb
log "finished NLP_HW3_NTHU_115065538_submission22d.ipynb (exit $?)"
log "queue done"
