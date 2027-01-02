#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Queue for submissions 21b and 21c: wait until the 20f/21 queue has started both notebooks; then 21b takes the
# first GPU that frees up and 21c takes the other GPU when it frees up (they run in parallel).
# Runs headless (nbconvert --inplace), so outputs are saved into the notebook files.
# Usage (from the project root):  setsid nohup bash analysis/queues/run_queue_21b_21c.sh > analysis/queue_21b_21c.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
MAIN_LOG=analysis/queue_20f_21.log
CLAIM_FILE=analysis/.queue_21b_gpu
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null; }
free_now() { local m; m=$(used "$1"); [ -n "$m" ] && [ "$m" -lt 2000 ]; }
run_nb() {   # $1 = GPU, $2 = notebook
  log "start $2 on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 "$2"
  log "finished $2 (exit $?)"
}
wait_free() {   # $@ = candidate GPUs; prints the first one that stays free for a minute
  while true; do
    for g in "$@"; do
      if free_now "$g"; then sleep 60; free_now "$g" && { echo "$g"; return; }; fi
    done
    sleep 120
  done
}

rm -f "$CLAIM_FILE"
log "waiting until the main queue has started both 20f and 21"
until grep -q "start NLP_HW3_NTHU_115065538_submission20f.ipynb" "$MAIN_LOG" 2>/dev/null \
   && grep -q "start NLP_HW3_NTHU_115065538_submission21.ipynb" "$MAIN_LOG" 2>/dev/null; do sleep 60; done
log "20f and 21 are running; waiting for a GPU to free up"
sleep 300

G1=$(wait_free 0 1)
echo "$G1" > "$CLAIM_FILE"
run_nb "$G1" NLP_HW3_NTHU_115065538_submission21b.ipynb &   # 21b: first GPU to free up
OTHER=$((1 - G1))
log "21b took GPU $G1; 21c waits for GPU $OTHER"
G2=$(wait_free "$OTHER")
(   # 21c: the other GPU. Smoke test first (it could not run earlier: both GPUs were busy); full run only if it passes.
  log "21c smoke test on GPU $G2"
  nlp-hw3/bin/python analysis/notebook_builders/build_nb21c.py --force --out _smoke_nb21c.ipynb > /dev/null
  if SUB21C_SMOKE=1 CUDA_VISIBLE_DEVICES=$G2 nlp-hw3/bin/jupyter nbconvert --to notebook --execute \
       --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=nlp-hw3 _smoke_nb21c.ipynb \
       --output analysis/queue_21c_smoke_result.ipynb; then
    log "21c smoke test passed; deleting its files and building the real notebook"
    rm -rf _smoke_nb21c.ipynb bert_student_output/models/classifiers/*smoke* bert_student_output/cache/cls_probs/*smoke* \
           bert_student_output/submission-21c-smoke*
    nlp-hw3/bin/python analysis/notebook_builders/build_nb21c.py --force > /dev/null
    run_nb "$G2" NLP_HW3_NTHU_115065538_submission21c.ipynb
  else
    log "21c smoke test FAILED (see analysis/queue_21c_smoke_result.ipynb); 21c not run"
  fi
) &
wait
rm -f "$CLAIM_FILE"
log "queue done"
