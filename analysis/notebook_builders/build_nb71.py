# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_sub71.ipynb: experiment 71, encoder group trained on realistic retrieval noise
(RetRobust, Yoran et al. 2023 / RAAT idea, without any LLM-generated data).

49's encoder group n (four encoders, seed 2026, 1-epoch OCNLI warm-up without neutral, 2 CFEVER epochs, 20c evidence at
inference) with ONE change, the training contexts of original train claims:
- ranking for verifiable train claims = 65's out-of-fold sub14 rerankers (RoBERTa + DeBERTa, z-scored per arch and fold,
  summed), so the rerankers never saw the claims they rank; NEI claims keep the sub15 ranking (unchanged).
- an original SUPPORTS / REFUTES claim whose realistic top 5 contains a complete gold group: same as before (that set is what
  gold-first produced anyway).
- one whose realistic top 5 lacks every complete gold group: context = that realistic top 5, label NOT ENOUGH INFO
  (fixed in advance: under strict scoring an S/R answer on incomplete evidence never scores, and the realistic miss is
  exactly what a gold-NEI test claim looks like). It still serves as a source for the synthetic refutes / NEI examples.
- class balancing and every augmentation are 49's code unchanged (fewer synthetic NEI are needed).
No checkpoints, no saved weights (disk); probabilities go to cls_probs_sub71r_*.pt. Everything after the encoder cell is dropped.
Run from the project root:  python analysis/notebook_builders/build_nb71.py [--force]"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path("NLP_HW3_NTHU_115065538_sub71.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb49.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb49.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
src = lambda c: "".join(c["source"])
find = lambda key: next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and key in src(c))


def patch(i, pairs):
    text = src(cells[i])
    for old, new in pairs:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    cells[i]["source"] = text.splitlines(keepends=True)


# training-data cell: optional realistic relabelling of original S/R claims
patch(find("def build_training("), [
    ("def build_training(data, ranked_list, verbose=False, partial_nei=False):",
     "realistic_state = {\"relabeled\": 0, \"S\": 0, \"R\": 0}\n"
     "def build_training(data, ranked_list, verbose=False, partial_nei=False, realistic=False):"),
    ("            if label == \"SUPPORTS\":\n                supports_sources.append((i, group))\n",
     "            if label == \"SUPPORTS\":\n                supports_sources.append((i, group))\n"
     "            top = {tuple(e) for e in ranked[:EVIDENCE_TOP_K]}\n"
     "            if realistic and not any({(item[2], item[3]) for item in g} <= top for g in row.evidence):\n"
     "                # 71：實際檢索（out-of-fold）的前 5 句沒有任何一組完整的標準證據 → 用這 5 句，標成 NEI\n"
     "                realistic_state[\"relabeled\"] += 1; realistic_state[label[0]] += 1\n"
     "                evidence, label = ranked[:EVIDENCE_TOP_K], \"NOT ENOUGH INFO\"\n"),
])

# encoder cell: new prefix, OOF ranking + realistic data, no checkpoints, no 49 cache
enc = find("new_probs = {}")
patch(enc, [
    ("    def save_checkpoint(epoch, step, total_loss):\n",
     "    def save_checkpoint(epoch, step, total_loss):\n"
     "        if NO_CKPT:\n"
     "            return   # 71：不存 checkpoint（磁碟空間；DeBERTa 的 optimizer 狀態約 8.5 GB）\n"),
    ("enc_claims, enc_contexts, enc_targets = cls_claims, cls_contexts, cls_targets",
     "NO_CKPT = True\n"
     "# 71：65 的 out-of-fold re-ranker 分數（每個 train claim 由沒看過它的 fold 的模型評分）\n"
     "oof = {}\n"
     "for arch in (\"roberta\", \"deberta\"):\n"
     "    for k in range(4):\n"
     "        part = json.loads((OUTPUT_DIR / \"data/crossfit65\" / f\"scores_{arch}_fold{k}.json\").read_text(encoding=\"utf-8\"))\n"
     "        values = np.array([v for items in part.values() for v, _, _ in items]); mean_, std_ = values.mean(), values.std()\n"
     "        for key, items in part.items():\n"
     "            oof.setdefault(int(key), {}).setdefault(arch, {}).update({(p, s): (v - mean_) / std_ for v, p, s in items})\n"
     "oof_ranked = list(train_ranked)\n"
     "for i, d in oof.items():\n"
     "    r, de = d[\"roberta\"], d[\"deberta\"]; floor = min(de.values())\n"
     "    oof_ranked[i] = [[p, s] for p, s in sorted(r, key=lambda q: -(r[q] + de.get(q, floor)))]\n"
     "verifiable_idx = [i for i, l in enumerate(train_df[\"label\"]) if l.upper() != \"NOT ENOUGH INFO\"]\n"
     "assert set(oof) == set(verifiable_idx), (len(oof), len(verifiable_idx))\n"
     "missing = {p for i in oof for p, _ in oof_ranked[i][:EVIDENCE_TOP_K]} - set(page_sentences)\n"
     "if missing:   # 頁面句子：補讀 out-of-fold 前 5 句用到、先前沒載入的頁面\n"
     "    with Path(\"wiki_pages.jsonl\").open(encoding=\"utf-8\") as file:\n"
     "        for line in file:\n"
     "            page = json.loads(line)\n"
     "            if page[\"id\"] in missing:\n"
     "                page_sentences[page[\"id\"]] = {int(x[0]): x[1].strip() for x in (r.split(\"\\t\") for r in page[\"lines\"].split(\"\\n\"))\n"
     "                                              if len(x) >= 2 and x[0].isdigit() and x[1].strip()}\n"
     "print(\"71：out-of-fold 排序\", len(oof), \"題；補讀頁面\", len(missing))\n"
     "enc_claims, enc_contexts, enc_targets = build_training(train_df, oof_ranked, verbose=True, realistic=True)\n"
     "print(\"71：前 5 句缺完整標準證據而改標 NEI：\", realistic_state, \"｜訓練筆數\", len(enc_targets),\n"
     "      collections.Counter(labels[t] for t in enc_targets), flush=True)"),
])
text = src(cells[enc])
assert 'NEW_PREFIX' in text
cells[enc]["source"] = [l for l in text.splitlines(keepends=True)]
notebook["cells"] = cells[:enc + 1]
params = find("NEW_PREFIX = \"sub49n\"")
patch(params, [('NEW_PREFIX = "sub49n"', 'NEW_PREFIX = "sub71r"'),
               ('EXPERIMENT_TAG = "submission-49"', 'EXPERIMENT_TAG = "submission-71"')])
cells[0]["source"] = ["# 71：用實際檢索雜訊訓練 encoder（49 的 n 組設定；只改原始 train claim 的訓練證據）\n", "\n",
                      "verifiable train claim 的排序改用 65 的 out-of-fold re-ranker；前 5 句缺完整標準證據者用這 5 句、標成 NEI。"
                      "不存 checkpoint、不存權重；機率存成 `cls_probs_sub71r_*.pt`。\n"]
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(notebook["cells"]))
