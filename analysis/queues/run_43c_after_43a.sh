#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 43c reuses 43a's caches; start it on GPU 0 only after 43a has finished (both queue on GPU 0's lock).
cd "$(dirname "$0")/../.." || exit 1
until grep -q "finished NLP_HW3_NTHU_115065538_submission43a.ipynb (exit 0)" analysis/queue_43a.log 2>/dev/null; do
  grep -q "43a smoke test FAILED\|submission43a.ipynb (exit [1-9]" analysis/queue_43a.log 2>/dev/null && { echo "43a failed; 43c not started"; exit 1; }
  sleep 120
done
exec bash analysis/queues/run_one_gpu.sh 43c 0
