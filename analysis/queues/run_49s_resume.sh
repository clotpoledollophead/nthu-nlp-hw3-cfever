#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Resume 49s on GPU 0 after the SWA out-of-memory fix (cached encoders reused; DeBERTa resumes from its checkpoint). No smoke test.
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
until mkdir analysis/.gpu0.lock 2>/dev/null; do sleep 60; done
trap 'rmdir analysis/.gpu0.lock 2>/dev/null' EXIT
log "resume NLP_HW3_NTHU_115065538_submission49s.ipynb on GPU 0"
CUDA_VISIBLE_DEVICES=0 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission49s.ipynb
log "finished NLP_HW3_NTHU_115065538_submission49s.ipynb (exit $?)"
