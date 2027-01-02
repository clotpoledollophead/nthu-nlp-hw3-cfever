#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Conditional queue for submission 26e (second seed of 26d's recipe): waits for 26d to finish, reads its dev strict,
# and runs 26e on GPU 0 only if 26d beats 24e (dev strict > 2341). Smoke test first, then the full notebook.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_queue_26e.sh > analysis/queue_26e.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
BAR=2341
G=0
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
free_now() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null); [ -n "$m" ] && [ "$m" -lt 2000 ]; }

log "waiting for 26d to finish"
until grep -q "finished NLP_HW3_NTHU_115065538_submission26d.ipynb" analysis/queue_26.log 2>/dev/null; do sleep 60; done
score=$(nlp-hw3/bin/python -c '
import json
d = json.load(open("bert_student_output/submission-26d-dev-diagnostics.json", encoding="utf-8"))
print(next(v["strict_hits"] for k, v in d.items() if k.startswith("submission 26d（本次")))' 2>/dev/null)
log "26d dev strict: ${score:-unknown} (bar: > $BAR)"
if [ -z "$score" ] || [ "$score" -le "$BAR" ]; then log "26d did not beat 24e; 26e not run"; exit 0; fi

while true; do
  if free_now $G && mkdir "analysis/.gpu$G.lock" 2>/dev/null; then
    sleep 60
    if free_now $G; then break; fi
    rmdir "analysis/.gpu$G.lock"
  fi
  sleep 120
done
log "26e smoke test on GPU $G"
nlp-hw3/bin/python analysis/notebook_builders/build_nb26e.py --force --out _smoke_nb26e.ipynb > /dev/null
if env SUB26E_SMOKE=1 CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute \
     --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb26e.ipynb \
     --output analysis/queue_26e_smoke_result.ipynb; then
  log "26e smoke test passed; deleting its files and building the real notebook"
  rm -rf _smoke_nb26e.ipynb bert_student_output/models/classifiers/sub26esmoke* bert_student_output/cache/cls_probs/cls_probs_sub26esmoke* \
         bert_student_output/submission-26e-smoke*
  nlp-hw3/bin/python analysis/notebook_builders/build_nb26e.py --force > /dev/null
  log "start NLP_HW3_NTHU_115065538_submission26e.ipynb on GPU $G"
  CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission26e.ipynb
  log "finished NLP_HW3_NTHU_115065538_submission26e.ipynb (exit $?)"
else
  log "26e smoke test FAILED (see analysis/queue_26e_smoke_result.ipynb); 26e not run"
fi
rmdir "analysis/.gpu$G.lock"
