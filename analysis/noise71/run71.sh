#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 71 queue: wait for the Kaggle zip to finish, then train the realistic-noise encoder group on GPU 0, then score it on CPU.
#   nohup bash analysis/noise71/run71.sh > /dev/null 2>&1 &      log: analysis/noise71/queue71.log
cd "$(dirname "$0")/../.."
LOG=analysis/noise71/queue71.log
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
log "waiting for the zip"
while pgrep -f "zip -r -q cfever-saved-results" > /dev/null || pgrep -f "zip -T cfever-saved-results" > /dev/null; do sleep 30; done
FREE=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
log "zip done; free disk ${FREE} GB"
[ "$FREE" -ge 8 ] || { log "STOP: less than 8 GB free"; exit 1; }
log "start 71 on GPU 0"
CUDA_VISIBLE_DEVICES=0 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_sub71.ipynb >> analysis/noise71/train71.log 2>&1
RC=$?
log "notebook finished (exit $RC)"
[ $RC -eq 0 ] || exit $RC
nlp-hw3/bin/python analysis/noise71/score71.py >> $LOG 2>&1
log "scored (exit $?)"
