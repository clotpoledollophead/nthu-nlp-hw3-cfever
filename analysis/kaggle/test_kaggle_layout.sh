#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# Run a Kaggle notebook in a Kaggle-like layout and check that it reproduces its CSV byte for byte
# (USE_SAVED_WEIGHTS=1 GPU=1: weights mode on GPU 1, reports how the new CSV differs from the submitted one).
#   bash analysis/kaggle/test_kaggle_layout.sh 49 SCRATCH_DIR
# Inputs: competition files (symlinked) and the packaged dataset (kaggle_upload/cfever-saved-results) under SCRATCH_DIR/input;
# the notebook runs in SCRATCH_DIR/working with no GPU, no OpenCC (FORCE_OPENCC_SHIM=1) and Hugging Face offline.
set -e
cd "$(dirname "$0")/../.."
BASE=$1; TMP=$2
rm -rf "$TMP"; mkdir -p "$TMP/input/competition" "$TMP/working"
for f in train.jsonl dev.jsonl test.jsonl wiki_pages.jsonl sample_submission.csv; do ln -s "$PWD/$f" "$TMP/input/competition/$f"; done
cp -rl kaggle_upload/cfever-saved-results "$TMP/input/cfever-saved-results"   # hard links: no extra disk
NB="NLP_HW3_NTHU_115065538_kaggle_$BASE.ipynb"; [ -f "$NB" ] || NB="past_notebooks/$NB"   # older notebooks live in past_notebooks/
cp "$NB" "$TMP/nb.ipynb"
START=$(date +%s)
env KAGGLE_INPUT_DIR="$TMP/input" KAGGLE_WORKING_DIR="$TMP/working" FORCE_OPENCC_SHIM=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    USE_SAVED_WEIGHTS="${USE_SAVED_WEIGHTS:-0}" CUDA_VISIBLE_DEVICES="${GPU:-}" nlp-hw3/bin/jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=nlp-hw3 "$TMP/nb.ipynb" --output "$TMP/nb_out.ipynb"
TAG=$(python3 -c "import json,re;s=''.join(''.join(c['source']) for c in json.load(open('$TMP/nb.ipynb'))['cells']);print(re.search(r'EXPERIMENT_TAG = \"(submission-[^\"]+)\"',s).group(1))")
echo "run time: $(( $(date +%s) - START )) s"
if [ "${USE_SAVED_WEIGHTS:-0}" = "1" ]; then   # weights mode: a new CSV, compared with the submitted one
  nlp-hw3/bin/python -c "import pandas as pd,sys;a,b=(pd.read_csv(f,dtype=str) for f in sys.argv[1:]);d=(a.predicted_label!=b.predicted_label);e=(a.predicted_evidence!=b.predicted_evidence);print(f'weights mode: {len(a)} rows; labels differ {int(d.sum())} (real {int((d&(a.id.astype(int)<32000)).sum())}), evidence differs {int(e.sum())}')" "$TMP/working/submission.csv" "bert_student_output/past_submissions/$TAG/$TAG.csv"
  exit 0
fi
if cmp -s "$TMP/working/submission.csv" "bert_student_output/past_submissions/$TAG/$TAG.csv"; then
  echo "OK: $BASE reproduces $TAG.csv byte for byte"
elif nlp-hw3/bin/python -c "import pandas as pd,sys;a,b=(pd.read_csv(f,dtype=str) for f in sys.argv[1:]);sys.exit(0 if a.equals(b) else 1)" \
     "$TMP/working/submission.csv" "bert_student_output/past_submissions/$TAG/$TAG.csv"; then
  echo "OK: $BASE reproduces every row of $TAG.csv (bytes differ only in line endings)"
else
  echo "MISMATCH: $BASE"; exit 1
fi
