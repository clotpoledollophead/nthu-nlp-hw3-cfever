#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Wait for submission 30 to finish (it writes data/expanded_evidence_30.json), then run 30b on GPU 0.
cd "$(dirname "$0")/../.." || exit 1
until grep -q "^exit" analysis/queue_30.log 2>/dev/null; do sleep 60; done
echo "[$(date '+%m-%d %H:%M:%S')] 30 finished: $(grep '^exit' analysis/queue_30.log)"
[ -f bert_student_output/data/expanded_evidence_30.json ] || { echo "no expanded_evidence_30.json; 30b not run"; exit 1; }
CUDA_VISIBLE_DEVICES=0 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission30b.ipynb
echo "[$(date '+%m-%d %H:%M:%S')] finished 30b (exit $?)"
