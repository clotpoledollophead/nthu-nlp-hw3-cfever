# Written with help from Claude (Anthropic), a generative AI assistant.
"""Package the saved results the final notebook needs into a folder to upload as one Kaggle Dataset.

  python analysis/kaggle/package_dataset.py [OUT_DIR]      (default: kaggle_upload/cfever-saved-results)

Copies only the files listed in analysis/kaggle/manifest.txt (the ones the final notebook reads or checks: the
needed prediction caches and reranker scores, evidence lists, a few earlier CSVs/diagnostics, OCNLI, small config files).
Also writes data/ocnli_s2t.json: the OCNLI sentences converted to traditional Chinese with OpenCC, so the notebook can run
on Kaggle without installing OpenCC (no internet needed), and data/opencc_t2s.json: every word 29e converts with OpenCC
t2s (the words of all cached diff hints, plus the function words of its paraphrase filter).
The course data (train/dev/test.jsonl, wiki_pages.jsonl, sample_submission.csv) is NOT included: attach the competition data.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import opencc

SRC = Path("bert_student_output")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("kaggle_upload/cfever-saved-results")

dest = OUT / "bert_student_output"
if dest.exists():
    shutil.rmtree(dest)
dest.mkdir(parents=True)
MANIFEST = Path(__file__).with_name("manifest.txt")   # only the files the final notebook reads or checks
listed = [l.strip() for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
for rel in listed:
    target = OUT / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if Path(rel).stat().st_size >= 50 * 2**20:   # large files (model weights): hard link, no extra disk space
        try:
            os.link(rel, target); continue
        except OSError:
            pass
    shutil.copy2(rel, target)

convert = opencc.OpenCC("s2t").convert
mapping = {}
for split in ("train", "dev"):
    for line in (SRC / "data" / f"ocnli_{split}.json").open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            for key in ("sentence1", "sentence2"):
                mapping.setdefault(row[key], convert(row[key]))
(dest / "data" / "ocnli_s2t.json").write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")

# 29e：詞林查詢前的 t2s。輸入是差異提示中的詞（「【差異】a↔b；c↔d　」）與 29d 的繫詞／虛詞。
t2s = opencc.OpenCC("t2s").convert
words = set("是 爲 為 乃 係 即 就是 都是 也是 被 由 在 於 于 的 了 之 者 著 着 過".split())
for path in sorted((SRC / "cache" / "diff_hints").glob("hints_*.json")):
    for hint in json.loads(path.read_text(encoding="utf-8")):
        if hint.startswith("【差異】"):
            for pair in hint[len("【差異】"):].rstrip("　").split("；"):
                words.update(pair.split("↔"))
# USE_SAVED_WEIGHTS: the DeBERTa encoder reads simplified Chinese, so its inputs (every dev / test claim and its 20c evidence
# context, built exactly as the notebook's build_context) are converted here too.
import re
ev20c = json.loads((SRC / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
need = {p for split in ("dev", "test") for e in ev20c[f"{split}_evidence"] for p, _ in e}
page_sentences = {}
with open("wiki_pages.jsonl", encoding="utf-8") as file:
    for line in file:
        page = json.loads(line)
        if page["id"] in need:
            page_sentences[page["id"]] = {int(x[0]): x[1].strip() for x in (r.split("\t") for r in page["lines"].split("\n"))
                                          if len(x) >= 2 and x[0].isdigit() and x[1].strip()}
base_title = lambda page_id: re.sub(r"_\(.*\)$", "", page_id).replace("_", " ").replace(" ", "")
def build_context(evidence):   # = the notebook's build_context
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][sid] for sid in sentence_ids))
    return " ".join(parts)
texts = set()
for split in ("dev", "test"):
    texts.update(json.loads(l)["claim"] for l in open(f"{split}.jsonl", encoding="utf-8-sig") if l.strip())
    texts.update(build_context(e) for e in ev20c[f"{split}_evidence"])
words |= texts
(dest / "data" / "opencc_t2s.json").write_text(json.dumps({w: t2s(w) for w in sorted(words)}, ensure_ascii=False), encoding="utf-8")

size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
print(f"wrote {dest}  ({size / 2**20:.0f} MB; {len(listed)} files from the manifest; {len(mapping)} OCNLI conversions; {len(words)} t2s words)")
