#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Restart submission 21 (20e labels) on GPU 1; resume the paused 21b/21c queue once 21 holds GPU 1.
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "start NLP_HW3_NTHU_115065538_submission21.ipynb (20e labels) on GPU 1"
CUDA_VISIBLE_DEVICES=1 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission21.ipynb &
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)" -gt 2000 ]; do sleep 20; done
log "21 holds GPU 1; resuming the 21b/21c queue (pid 280352)"
kill -CONT 280352
wait
log "finished NLP_HW3_NTHU_115065538_submission21.ipynb (exit $?)"
