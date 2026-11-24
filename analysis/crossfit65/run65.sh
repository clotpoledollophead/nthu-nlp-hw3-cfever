#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 65 queue: one GPU runs the given (arch fold) jobs in order; each job skips itself if its scores exist.
# Usage: bash analysis/crossfit65/run65.sh <gpu> "deberta 0" "deberta 1" "roberta 0" "roberta 1"
cd /home/S115065538/nthu-nlp-hw3-cfever
GPU=$1; shift
for job in "$@"; do
  set -- $job
  echo "$(date '+%F %T') start $1 fold $2 on GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU nlp-hw3/bin/python analysis/crossfit65/crossfit65.py $1 $2 2>&1 | grep -v -i "warning\|UNEXPECTED\|MISSING\|Notes:\|can be ignored\|newly initialized"
  echo "$(date '+%F %T') end $1 fold $2 exit ${PIPESTATUS[0]}"
done
