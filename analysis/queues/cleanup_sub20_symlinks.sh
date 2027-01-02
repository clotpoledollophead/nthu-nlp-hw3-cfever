#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Remove the temporary symlinks to archived sub-20 outputs once 20f and 21 have both finished.
cd "$(dirname "$0")/../.." || exit 1
until grep -q "finished NLP_HW3_NTHU_115065538_submission20f.ipynb" analysis/queue_20f_21.log 2>/dev/null \
   && grep -q "finished NLP_HW3_NTHU_115065538_submission21.ipynb" analysis/queue_21_restart.log 2>/dev/null; do sleep 120; done
find bert_student_output -maxdepth 1 -type l -name 'submission-20*' -print -delete
echo "[$(date '+%m-%d %H:%M:%S')] removed sub-20 symlinks"
