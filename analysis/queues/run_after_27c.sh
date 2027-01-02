#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Start submission 27e on GPU 1 once 27c has finished.
cd "$(dirname "$0")/../.." || exit 1
until grep -q "finished NLP_HW3_NTHU_115065538_submission27c.ipynb" analysis/queue_27c.log 2>/dev/null; do sleep 60; done
exec bash analysis/queues/run_one_gpu.sh 27e 1
