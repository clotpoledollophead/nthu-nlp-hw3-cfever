#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Start submission 27d on GPU 0 once 27b has finished (27d re-scores 27b from its outputs).
cd "$(dirname "$0")/../.." || exit 1
until grep -q "finished NLP_HW3_NTHU_115065538_submission27b.ipynb" analysis/queue_27b.log 2>/dev/null; do sleep 60; done
exec bash analysis/queues/run_one_gpu.sh 27d 0
