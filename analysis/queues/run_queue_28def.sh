#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# 28d on GPU 0 after 28b; 28e then 28f on GPU 1 after 28c (28f reuses 28c's and 28e's zero-shot scores).
cd "$(dirname "$0")/../.." || exit 1
( until grep -q "finished NLP_HW3_NTHU_115065538_submission28b.ipynb\|28b smoke test FAILED" analysis/queue_28b.log 2>/dev/null; do sleep 60; done
  bash analysis/queues/run_one_gpu.sh 28d 0 > analysis/queue_28d.log 2>&1 ) &
( until grep -q "finished NLP_HW3_NTHU_115065538_submission28c.ipynb\|28c smoke test FAILED" analysis/queue_28c.log 2>/dev/null; do sleep 60; done
  bash analysis/queues/run_one_gpu.sh 28e 1 > analysis/queue_28e.log 2>&1
  bash analysis/queues/run_one_gpu.sh 28f 1 > analysis/queue_28f.log 2>&1 ) &
wait
