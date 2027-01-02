#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Queue for submission 22: wait until 21b and 21c are both done (22's recipe choice reads their diagnostics),
# then take the first free GPU, smoke-test, and run the full notebook only if the smoke test passes.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_queue_22.sh > analysis/queue_22.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
free_now() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null); [ -n "$m" ] && [ "$m" -lt 2000 ]; }
log "waiting for the 21b/21c queue to finish"
until grep -q "queue done" analysis/queue_21b_21c.log 2>/dev/null; do sleep 120; done
log "21b/21c done; waiting for a free GPU"
G=""
while [ -z "$G" ]; do
  for g in 0 1; do if free_now "$g"; then sleep 60; free_now "$g" && { G=$g; break; }; fi; done
  [ -z "$G" ] && sleep 120
done
log "22 smoke test on GPU $G"
nlp-hw3/bin/python analysis/notebook_builders/build_nb22.py --force --out _smoke_nb22.ipynb > /dev/null
if SUB22_SMOKE=1 CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute \
     --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb22.ipynb \
     --output analysis/queue_22_smoke_result.ipynb; then
  log "22 smoke test passed; deleting its files and building the real notebook"
  rm -rf _smoke_nb22.ipynb bert_student_output/models/classifiers/*smoke* bert_student_output/cache/cls_probs/*smoke* \
         bert_student_output/submission-22-smoke*
  nlp-hw3/bin/python analysis/notebook_builders/build_nb22.py --force > /dev/null
  log "start NLP_HW3_NTHU_115065538_submission22.ipynb on GPU $G"
  CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission22.ipynb
  log "finished NLP_HW3_NTHU_115065538_submission22.ipynb (exit $?)"
else
  log "22 smoke test FAILED (see analysis/queue_22_smoke_result.ipynb); 22 not run"
fi
log "queue done"
