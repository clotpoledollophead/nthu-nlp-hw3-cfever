#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 43c reuses 43a's caches; start it on GPU 0 only after 43a has finished (both queue on GPU 0's lock).
cd "$(dirname "$0")/.." || exit 1
until grep -q "finished NLP_HW3_NTHU_115065538_submission43a.ipynb" analysis/queue_43a.log 2>/dev/null; do sleep 120; done
exec bash analysis/run_one_gpu.sh 43c 0
