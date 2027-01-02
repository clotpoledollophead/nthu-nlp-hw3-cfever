#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Retrain group a's encoders (weights deleted by mistake on 2026-11-22) on whichever GPU frees first.
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
while true; do
  for G in 0 1; do mkdir "analysis/.gpu$G.lock" 2>/dev/null && break 2; done
  sleep 60
done
trap 'rmdir analysis/.gpu$G.lock 2>/dev/null' EXIT
log "retrain20fA on GPU $G"
CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_retrain20fA.ipynb
log "finished retrain20fA (exit $?)"
ls -la bert_student_output/models/classifiers/cls_model_sub20fA_*/model.safetensors
