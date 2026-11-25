#!/bin/bash
# 73: score the alias candidate sets with the 6 W/X/Y adapters on both GPUs, then decide. Log: analysis/alias73/queue73.log
cd "$(dirname "$0")/../.."
export SETS_DIR=bert_student_output/data/alias73
LOG=analysis/alias73/queue73.log
echo "[$(date '+%m-%d %H:%M')] start" >> $LOG
CUDA_VISIBLE_DEVICES=0 nlp-hw3/bin/python analysis/evidence57/score57.py sub24e sub27bY >> analysis/alias73/score_gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nlp-hw3/bin/python analysis/evidence57/score57.py sub27bX >> analysis/alias73/score_gpu1.log 2>&1 &
wait
echo "[$(date '+%m-%d %H:%M')] scored: $(ls $SETS_DIR/probs_*.pt | wc -l) of 6" >> $LOG
nlp-hw3/bin/python analysis/alias73/decide73.py >> $LOG 2>&1
echo "[$(date '+%m-%d %H:%M')] decided (exit $?)" >> $LOG
