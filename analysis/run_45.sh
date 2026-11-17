#!/bin/bash
# 45: waits for whichever GPU lock frees first (polls every 20 s; the queue polls every 60 s), runs exclusively.
cd /home/S115065538/nthu-nlp-hw3-cfever
G=""
while [ -z "$G" ]; do for g in 0 1; do mkdir "analysis/.gpu$g.lock" 2>/dev/null && G=$g && break; done; [ -z "$G" ] && sleep 20; done
trap 'rmdir analysis/.gpu$G.lock 2>/dev/null' EXIT
echo "[$(date +%m-%d\ %H:%M)] start full 45 on GPU $G" >> analysis/queue_45.log
CUDA_VISIBLE_DEVICES=$G HF_HUB_OFFLINE=1 nlp-hw3/bin/python analysis/cpu_checks/slot45.py >> analysis/queue_45.log 2>&1 && \
  nlp-hw3/bin/python analysis/cpu_checks/slot45_eval.py >> analysis/queue_45.log 2>&1 && echo "[$(date +%m-%d\ %H:%M)] finished 45" >> analysis/queue_45.log || echo "[$(date +%m-%d\ %H:%M)] 45 FAILED" >> analysis/queue_45.log
