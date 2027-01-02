#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Queue for submissions 24e, 25b, 25, 24d (after 24c has a GPU): each takes a free GPU (lock directory per GPU so two jobs never share one),
# smoke-tests, and runs the full notebook only if the smoke test passes. Order: 24e, 25b, 25, 24d.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_queue_25.sh > analysis/queue_25.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
free_now() { local m; m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null); [ -n "$m" ] && [ "$m" -lt 2000 ]; }
claim_gpu() {   # prints the claimed GPU id
  while true; do
    for g in 1 0; do
      if free_now "$g" && mkdir "analysis/.gpu$g.lock" 2>/dev/null; then
        sleep 60
        if free_now "$g"; then echo "$g"; return; fi
        rmdir "analysis/.gpu$g.lock"
      fi
    done
    sleep 120
  done
}
run_job() {   # name, smoke env var
  local name=$1 smoke=$2 G
  G=$(claim_gpu)
  log "$name smoke test on GPU $G"
  nlp-hw3/bin/python analysis/notebook_builders/build_nb$name.py --force --out _smoke_nb$name.ipynb > /dev/null
  if env "$smoke=1" CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute \
       --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb$name.ipynb \
       --output analysis/queue_${name}_smoke_result.ipynb; then
    log "$name smoke test passed; deleting its files and building the real notebook"
    rm -rf _smoke_nb$name.ipynb bert_student_output/models/classifiers/sub${name}smoke* bert_student_output/cache/cls_probs/cls_probs_sub${name}smoke* \
           bert_student_output/submission-$name-smoke*
    nlp-hw3/bin/python analysis/notebook_builders/build_nb$name.py --force > /dev/null
    log "start NLP_HW3_NTHU_115065538_submission$name.ipynb on GPU $G"
    CUDA_VISIBLE_DEVICES=$G nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_submission$name.ipynb
    log "finished NLP_HW3_NTHU_115065538_submission$name.ipynb (exit $?)"
  else
    log "$name smoke test FAILED (see analysis/queue_${name}_smoke_result.ipynb); $name not run"
  fi
  rmdir "analysis/.gpu$G.lock"
}
log "waiting until 24c has a GPU"
until grep -q "24c smoke test on GPU" analysis/queue_24bcd.log 2>/dev/null; do sleep 60; done
run_job 24e SUB24E_SMOKE &
until grep -q "24e smoke test on GPU" analysis/queue_25.log 2>/dev/null; do sleep 60; done
run_job 25b SUB25B_SMOKE &
until grep -q "25b smoke test on GPU" analysis/queue_25.log 2>/dev/null; do sleep 60; done
run_job 25 SUB25_SMOKE &
until grep -q "25 smoke test on GPU" analysis/queue_25.log 2>/dev/null; do sleep 60; done
run_job 24d SUB24D_SMOKE &
wait
log "queue done"
