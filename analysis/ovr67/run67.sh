#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 67 queue: wait until one of the two 65 queues (PIDs given) ends, then on that GPU run the smoke test, the refutes-vs-rest
# adapter (OVR_CLASS=1) and the CPU gate. Usage: bash analysis/ovr67/run67.sh <pid_gpu0> <pid_gpu1>
cd /home/S115065538/nthu-nlp-hw3-cfever
PKL=bert_student_output/data/rwkv54/rwkv_inputs.pkl
echo "$(date '+%F %T') waiting for a GPU (65 queue PIDs $1 on GPU 0, $2 on GPU 1)"
while true; do
  if ! kill -0 $1 2>/dev/null; then GPU=0; break; fi
  if ! kill -0 $2 2>/dev/null; then GPU=1; break; fi
  sleep 60
done
echo "$(date '+%F %T') GPU $GPU free; smoke test"
OVR_SMOKE=1 OVR_CLASS=1 CUDA_VISIBLE_DEVICES=$GPU nlp-hw3/bin/python analysis/ovr67/train_ovr67.py $PKL 2>&1 | grep -v -i "warning"
if [ ${PIPESTATUS[0]} -ne 0 ]; then echo "$(date '+%F %T') smoke test FAILED"; exit 1; fi
rm -f bert_student_output/data/ovr67/ovr67smoke_c1_*.pt
echo "$(date '+%F %T') smoke passed; full refutes-vs-rest run on GPU $GPU"
OVR_CLASS=1 CUDA_VISIBLE_DEVICES=$GPU nlp-hw3/bin/python analysis/ovr67/train_ovr67.py $PKL 2>&1 | grep -v -i "warning"
echo "$(date '+%F %T') train exit ${PIPESTATUS[0]}"
nlp-hw3/bin/python analysis/ovr67/gate67.py 2>&1 | tail -9
echo "$(date '+%F %T') done"
