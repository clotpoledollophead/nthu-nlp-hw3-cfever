#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 41c reads the caches of 39a / 39b / 40, so it does not need a whole GPU: smoke test, then the full notebook.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_41c.sh 1 > analysis/queue_41c.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
G=$1; NAME=41c
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
PY=nlp-hw3/bin/python; JUP=nlp-hw3/bin/jupyter
log "$NAME smoke test on GPU $G"
$PY analysis/notebook_builders/build_nb$NAME.py --force --out _smoke_nb$NAME.ipynb > /dev/null
if ! SUB41C_SMOKE=1 CUDA_VISIBLE_DEVICES=$G $JUP nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
       --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb$NAME.ipynb --output analysis/queue_${NAME}_smoke_result.ipynb; then
  log "$NAME smoke test FAILED (see analysis/queue_${NAME}_smoke_result.ipynb)"; exit 1
fi
log "$NAME smoke test passed; deleting its files"
rm -rf _smoke_nb$NAME.ipynb bert_student_output/models/classifiers/sub${NAME}smoke* \
       bert_student_output/cache/cls_probs/cls_probs_sub${NAME}smoke* bert_student_output/submission-$NAME-smoke*
$PY analysis/notebook_builders/build_nb$NAME.py --force > /dev/null
log "start NLP_HW3_NTHU_115065538_submission$NAME.ipynb on GPU $G"
CUDA_VISIBLE_DEVICES=$G $JUP nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission$NAME.ipynb
log "finished NLP_HW3_NTHU_115065538_submission$NAME.ipynb (exit $?)"
