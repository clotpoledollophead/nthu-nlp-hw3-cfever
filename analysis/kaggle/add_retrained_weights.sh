#!/bin/bash
# Written with help from Claude (Anthropic), a generative AI assistant.
# After run_retrain_ckpt.sh: add the retrained weights of groups n (49) and a (20f) to the Kaggle dataset, repackage the folder
# (weights hard-linked, no extra disk), re-run the Kaggle-layout tests, and zip the folder (replaces the stale
# kaggle_upload/cfever-saved-results.zip). Usage: bash analysis/kaggle/add_retrained_weights.sh <run_retrain_ckpt pid>
cd /home/S115065538/nthu-nlp-hw3-cfever
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
while kill -0 $1 2>/dev/null; do sleep 120; done
log "retrains finished"
for n in 49n 20fA; do
  grep -q "finished retrain$n (exit 0)" analysis/queue_retrain$n.log || { log "STOP: retrain$n did not exit 0"; exit 1; }
done
W=$(ls bert_student_output/models/classifiers/cls_model_sub49n_*/model.safetensors bert_student_output/models/classifiers/cls_model_sub20fA_*/model.safetensors 2>/dev/null | wc -l)
[ "$W" -eq 8 ] || { log "STOP: expected 8 model.safetensors, found $W"; exit 1; }
nlp-hw3/bin/python - <<'PY'
from pathlib import Path
m = Path("analysis/kaggle/manifest.txt"); have = set(m.read_text(encoding="utf-8").splitlines())
new = [str(f) for pat in ("cls_model_sub49n_*", "cls_model_sub20fA_*")
       for d in sorted(Path("bert_student_output/models/classifiers").glob(pat)) for f in sorted(d.iterdir()) if f.is_file()]
add = [f for f in new if f not in have]
with m.open("a", encoding="utf-8") as fh:
    fh.write("# Retrained encoder weights, groups n (49) and a (20f), 2026-11-24 (not read by the notebooks, which use the caches)\n")
    fh.write("".join(f + "\n" for f in add))
print(f"manifest: +{len(add)} files")
PY
nlp-hw3/bin/python analysis/kaggle/package_dataset.py || { log "STOP: packaging failed"; exit 1; }
S=/tmp/claude-1037/-home-S115065538/0b303ab5-7ddf-4d4f-85ed-7b8e883775f3/scratchpad
for b in 57-49 63b-49 66-49; do bash analysis/kaggle/test_kaggle_layout.sh $b $S/kl_$b > $S/kl_$b.log 2>&1; grep -E "run time|OK:|MISMATCH" $S/kl_$b.log; done
grep -q MISMATCH $S/kl_*.log && { log "STOP: layout test failed"; exit 1; }
SIZE=$(du -s -BG kaggle_upload/cfever-saved-results | cut -f1 | tr -dc 0-9); FREE=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
log "folder ${SIZE} GB, free disk ${FREE} GB"
[ $FREE -ge $((SIZE + 3)) ] || { log "STOP: not enough disk to zip"; exit 1; }
cd kaggle_upload && rm -f cfever-saved-results.zip.new && zip -r -q cfever-saved-results.zip.new cfever-saved-results \
  && zip -T cfever-saved-results.zip.new && mv -f cfever-saved-results.zip.new cfever-saved-results.zip
log "zip: $(ls -la cfever-saved-results.zip)"
log "done"
