#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Wait for submission 30c (writes data/evidence_30c.json), then run 30d on GPU 0.
cd "$(dirname "$0")/../.." || exit 1
until grep -q "^exit" analysis/queue_30c.log 2>/dev/null; do sleep 60; done
echo "[$(date '+%m-%d %H:%M:%S')] 30c finished: $(grep '^exit' analysis/queue_30c.log)"
[ -f bert_student_output/data/evidence_30c.json ] || { echo "no evidence_30c.json; 30d not run"; exit 1; }
CUDA_VISIBLE_DEVICES=0 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission30d.ipynb
echo "[$(date '+%m-%d %H:%M:%S')] finished 30d (exit $?)"
