#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Run submission 22b on GPU 1 (it trains F, then waits for submission 22 to finish).
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "start NLP_HW3_NTHU_115065538_submission22b.ipynb on GPU 1"
CUDA_VISIBLE_DEVICES=1 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission22b.ipynb
log "finished NLP_HW3_NTHU_115065538_submission22b.ipynb (exit $?)"
