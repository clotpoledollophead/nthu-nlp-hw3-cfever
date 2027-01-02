#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Queue for submission 23: take the first free GPU, smoke-test, and run the full notebook only if the smoke test passes.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_queue_23.sh > analysis/queue_23.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
free_now() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null); [ -n "$m" ] && [ "$m" -lt 2000 ]; }
G=""
while [ -z "$G" ]; do
  for g in 0 1; do if free_now "$g"; then sleep 60; free_now "$g" && { G=$g; break; }; fi; done
  [ -z "$G" ] && sleep 120
done
log "23 smoke test on GPU $G"
nlp-hw3/bin/python analysis/notebook_builders/build_nb23.py --force --out _smoke_nb23.ipynb > /dev/null
if SUB23_SMOKE=1 CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute \
     --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb23.ipynb \
     --output analysis/queue_23_smoke_result.ipynb; then
  log "23 smoke test passed; deleting its files and building the real notebook"
  rm -rf _smoke_nb23.ipynb bert_student_output/models/classifiers/*smoke* bert_student_output/cache/cls_probs/*smoke* \
         bert_student_output/submission-23-smoke*
  nlp-hw3/bin/python analysis/notebook_builders/build_nb23.py --force > /dev/null
  log "start NLP_HW3_NTHU_115065538_submission23.ipynb on GPU $G"
  CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission23.ipynb
  log "finished NLP_HW3_NTHU_115065538_submission23.ipynb (exit $?)"
else
  log "23 smoke test FAILED (see analysis/queue_23_smoke_result.ipynb); 23 not run"
fi
log "queue done"
