#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Retrain encoder groups n (49) and a (20f) to save their weights, around the 65 and 67 GPU jobs:
#   49n  on the GPU that 67 does not take, once that GPU's 65 queue ends;
#   20fA on 67's GPU, once 67 (run67.sh) ends.
# Each waits for >= 20 GB free disk. Usage: bash analysis/queues/run_retrain_ckpt.sh <65 pid gpu0> <65 pid gpu1> <run67 pid>
cd /home/S115065538/nthu-nlp-hw3-cfever
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
P0=$1; P1=$2; P67=$3
until grep -q "GPU [01] free" bert_student_output/data/ovr67/queue67.log; do sleep 60; done
G67=$(grep -o "GPU [01] free" bert_student_output/data/ovr67/queue67.log | head -1 | cut -d' ' -f2)
OTHER=$((1 - G67)); if [ $OTHER -eq 0 ]; then OP=$P0; else OP=$P1; fi
log "67 took GPU $G67; 49n will use GPU $OTHER, 20fA GPU $G67"
disk_ok() { [ $(df --output=avail -BG . | tail -1 | tr -dc 0-9) -ge 20 ]; }
run() {   # name gpu
  until disk_ok; do log "$1: waiting for 20 GB free disk"; sleep 300; done
  log "start retrain$1 on GPU $2"
  CUDA_VISIBLE_DEVICES=$2 nlp-hw3/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=nlp-hw3 NLP_HW3_NTHU_115065538_retrain$1.ipynb
  log "finished retrain$1 (exit $?)"
}
( while kill -0 $OP 2>/dev/null; do sleep 60; done; run 49n $OTHER >> analysis/queue_retrain49n.log 2>&1 ) &
( while kill -0 $P67 2>/dev/null; do sleep 60; done; run 20fA $G67 >> analysis/queue_retrain20fA.log 2>&1 ) &
wait
log "both retrains finished"
ls -la bert_student_output/models/classifiers/cls_model_sub49n_*/model.safetensors bert_student_output/models/classifiers/cls_model_sub20fA_*/model.safetensors
df -h . | tail -1
