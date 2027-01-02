#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Submission 22e part 1 on GPU 1: per-sentence inference with the H and P adapters (fills the T caches).
# The full 22e notebook (which finds these caches) runs after 22d via run_22e.sh.
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "22e part 1 (T per-sentence inference) on GPU 1"
CUDA_VISIBLE_DEVICES=1 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 _precompute_nb22e.ipynb --output analysis/queue_22e_precompute_result.ipynb
log "22e part 1 finished (exit $?)"
rm -f _precompute_nb22e.ipynb
log "start NLP_HW3_NTHU_115065538_submission22e.ipynb once 22d is done (part 1 reads the caches; part 2 on CPU)"
until grep -q "finished NLP_HW3_NTHU_115065538_submission22d.ipynb" analysis/queue_22d.log 2>/dev/null; do sleep 120; done
CUDA_VISIBLE_DEVICES=1 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission22e.ipynb
log "finished NLP_HW3_NTHU_115065538_submission22e.ipynb (exit $?)"
log "queue done"
