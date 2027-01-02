#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Submission 27f (no training; CPU): build and run once 27e has finished.
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
until grep -q "finished NLP_HW3_NTHU_115065538_submission27e.ipynb" analysis/queue_27e.log 2>/dev/null; do sleep 60; done
nlp-hw3/bin/python analysis/notebook_builders/build_nb27f.py --force > /dev/null
log "start NLP_HW3_NTHU_115065538_submission27f.ipynb on CPU"
CUDA_VISIBLE_DEVICES="" nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission27f.ipynb
log "finished NLP_HW3_NTHU_115065538_submission27f.ipynb (exit $?)"
