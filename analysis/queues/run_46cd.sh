#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46c (Y, 3 epochs) then 46d (X, 3 epochs) on GPU 1, one after the other.
cd "$(dirname "$0")/../.." || exit 1
bash analysis/queues/run_one_gpu.sh 46c 1 > analysis/queue_46c.log 2>&1
bash analysis/queues/run_one_gpu.sh 46d 1 > analysis/queue_46d.log 2>&1
