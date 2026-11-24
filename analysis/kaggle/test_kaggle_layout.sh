#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Run a Kaggle notebook in a Kaggle-like layout and check that it reproduces its CSV byte for byte.
#   bash analysis/kaggle/test_kaggle_layout.sh 49 SCRATCH_DIR
# Inputs: competition files (symlinked) and the packaged dataset (kaggle_upload/cfever-saved-results) under SCRATCH_DIR/input;
# the notebook runs in SCRATCH_DIR/working with no GPU, no OpenCC (FORCE_OPENCC_SHIM=1) and Hugging Face offline.
set -e
cd "$(dirname "$0")/../.."
BASE=$1; TMP=$2
rm -rf "$TMP"; mkdir -p "$TMP/input/competition" "$TMP/working"
for f in train.jsonl dev.jsonl test.jsonl wiki_pages.jsonl sample_submission.csv; do ln -s "$PWD/$f" "$TMP/input/competition/$f"; done
cp -rl kaggle_upload/cfever-saved-results "$TMP/input/cfever-saved-results"   # hard links: no extra disk
cp "NLP_HW3_NTHU_115065538_kaggle_$BASE.ipynb" "$TMP/nb.ipynb"
START=$(date +%s)
env KAGGLE_INPUT_DIR="$TMP/input" KAGGLE_WORKING_DIR="$TMP/working" FORCE_OPENCC_SHIM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES="" nlp-hw3/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=nlp-hw3 "$TMP/nb.ipynb" --output "$TMP/nb_out.ipynb"
TAG=$(python3 -c "import json,re;s=''.join(''.join(c['source']) for c in json.load(open('$TMP/nb.ipynb'))['cells']);print(re.search(r'EXPERIMENT_TAG = \"(submission-[^\"]+)\"',s).group(1))")
echo "run time: $(( $(date +%s) - START )) s"
if cmp -s "$TMP/working/submission.csv" "bert_student_output/past_submissions/$TAG/$TAG.csv"; then
  echo "OK: $BASE reproduces $TAG.csv byte for byte"
elif nlp-hw3/bin/python -c "import pandas as pd,sys;a,b=(pd.read_csv(f,dtype=str) for f in sys.argv[1:]);sys.exit(0 if a.equals(b) else 1)" \
     "$TMP/working/submission.csv" "bert_student_output/past_submissions/$TAG/$TAG.csv"; then
  echo "OK: $BASE reproduces every row of $TAG.csv (bytes differ only in line endings)"
else
  echo "MISMATCH: $BASE"; exit 1
fi
