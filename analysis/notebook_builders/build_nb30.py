# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission30.ipynb: an expanded evidence candidate pool, re-scored by 20c's conditional reranker.

Diagnostic on 29e's 79 dev claims with the right label but incomplete evidence: 68 miss exactly one proof sentence; for 38
it is not in ANY cached candidate pool (26 sit within 2 lines of an output sentence; many are on other pages). Re-selecting
from the cached pools gained only +2 (word coverage cannot spot the second half of a proof).
Here the candidate list goes beyond 20c's pool (first-pass top 20 + hop pages):
  - first-pass encoder ranks 21-60 (own pages);
  - neighbours (+-1, +-2 lines) of each of the 5 output sentences;
  - every other sentence of the output pages' first 3 lines (page lead: definitions, aliases).
Each new candidate is scored by 20c's conditional reranker (claim + first-pass top sentence as <Found>), the same model and
prompt that chose 20c's slots 4-5. Rule (predeclared): keep 20c's first 4 sentences; slot 5 becomes the highest-scoring
candidate (conditional score) over 20c's whole second-round pool + the new candidates. Reference arm: slots 4-5 both re-chosen.
Labels are NOT touched: only the output evidence list changes. Outputs data/expanded_evidence_30.json (dev + test).
Run from the project root:  python analysis/notebook_builders/build_nb30.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission30.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb20c.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb20c.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
cond_cell = next(i for i in code_idx if "cond_cache = SCORES_DIR" in "".join(cells[i]["source"]))
cells = cells[:cond_cell + 1]   # params, data, first pass, combine, conditional scores (all cached); drop 20c's selection / CSV
param = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'EXPERIMENT_TAG = "submission-20c"' in "".join(c["source"]))
text = "".join(cells[param]["source"])
assert text.count('EXPERIMENT_TAG = "submission-20c"') == 1
text = text.replace('EXPERIMENT_TAG = "submission-20c"', 'EXPERIMENT_TAG = "submission-30"')
text += "\nEXPAND_OWN_TO, NEIGHBOUR_LINES, LEAD_LINES = 60, 2, 3   # 事先固定：擴大的候選句\n"
cells[param]["source"] = text.splitlines(keepends=True)

EXPAND = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 擴大候選句：第一輪 encoder 排名 21–60 的句子、5 句輸出句的前後 2 行、輸出頁面的前 3 行；用 20c 的條件式 re-ranker 評分。
sub20c = json.loads(next(p for p in (OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json",
                                     OUTPUT_DIR / "submission-20c-evidence.json") if p.exists()).read_text(encoding="utf-8"))
final20c = {"dev": [[tuple(e) for e in x] for x in sub20c["dev_evidence"]], "test": [[tuple(e) for e in x] for x in sub20c["test_evidence"]]}
extra_pages = set()
for split in ("dev", "test"):
    for items in base[split]:
        extra_pages.update(p for _, p, _ in items[:EXPAND_OWN_TO])
    for out in final20c[split]:
        extra_pages.update(p for p, _ in out)
missing = extra_pages - set(page_sentences)
if missing:
    with Path("wiki_pages.jsonl").open(encoding="utf-8") as file:
        for line in file:
            page = json.loads(line)
            if page["id"] in missing:
                page_sentences[page["id"]] = {int(r.split("\t")[0]): r.split("\t")[1].strip() for r in page["lines"].split("\n")
                                              if len(r.split("\t")) >= 2 and r.split("\t")[0].isdigit() and r.split("\t")[1].strip()}
new_items = []
for split in ("dev", "test"):
    for n, out in enumerate(final20c[split]):
        have = set(out) | set(cond[split][n]) | {anchor[split][n]}
        cands = [(p, s) for _, p, s in base[split][n][POOL_TOP:EXPAND_OWN_TO]]
        for p, s in out:
            cands += [(p, s + d) for d in range(-NEIGHBOUR_LINES, NEIGHBOUR_LINES + 1) if d]
            cands += [(p, k) for k in range(LEAD_LINES)]
        seen = set()
        for c in cands:
            if c not in have and c not in seen and c[1] in page_sentences.get(c[0], {}):
                seen.add(c)
                new_items.append((split, n, c[0], c[1]))
print("新的候選句（dev＋test）：", len(new_items), "；每題平均", round(len(new_items) / (len(final20c["dev"]) + len(final20c["test"])), 1))

new_cache = SCORES_DIR / f"rerank_scores_sub30_expand_{fingerprint(cond_train_fp, new_items, anchor)}.json"
if new_cache.exists():
    new_scores = json.loads(new_cache.read_text())
    print("讀取擴大候選句的分數：", new_cache.name)
else:
    started = time.time()
    tok = AutoTokenizer.from_pretrained(LLM_RERANKER)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_RERANKER, dtype=torch.float32).to(device)
    model = PeftModel.from_pretrained(model, ADAPTER_DIR).eval()
    answer_ids = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in ("no", "yes")], device=device)
    claims_of = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
    encoded = encode_cond(tok, [claims_of[sp][n] for sp, n, _, _ in new_items], [sentence_text(*anchor[sp][n]) for sp, n, _, _ in new_items],
                          [sentence_text(p, s) for _, _, p, s in new_items])
    order = sorted(range(len(encoded)), key=lambda j: len(encoded[j]))
    new_scores = [0.0] * len(encoded)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), COND_SCORE_BATCH):
            ids = order[start:start + COND_SCORE_BATCH]
            input_ids, attention = collate([encoded[j] for j in ids], tok.pad_token_id)
            logits = no_yes_logits(model, input_ids, attention, answer_ids).float().cpu()
            for j, value in zip(ids, (logits[:, 1] - logits[:, 0]).tolist()):
                new_scores[j] = value
            if (start // COND_SCORE_BATCH) % 1000 == 0:
                print(f"  評分 {min(start + COND_SCORE_BATCH, len(order))}/{len(order)}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    new_cache.write_text(json.dumps(new_scores))
    del model
    torch.cuda.empty_cache()
    print(f"擴大候選句評分完成：{(time.time() - started) / 60:.1f} 分鐘")
expanded = {split: [dict(cond[split][n]) for n in range(len(final20c[split]))] for split in ("dev", "test")}
for (split, n, p, s), v in zip(new_items, new_scores):
    expanded[split][n][(p, s)] = v

def reselect(split, slots):
    out = []
    for n, ev in enumerate(final20c[split]):
        keep = list(ev[:EVIDENCE_TOP_K - slots])
        pool_n = [(v, k) for k, v in expanded[split][n].items() if k not in keep]
        pool_n.sort(key=lambda x: -x[0])
        out.append([list(k) for _, k in pool_n[:slots]] if len(pool_n) >= slots else [list(k) for k in ev[EVIDENCE_TOP_K - slots:]])
        out[-1] = [list(k) for k in keep] + out[-1]
    return out

arms = {"20c": {sp: [[list(e) for e in x] for x in final20c[sp]] for sp in ("dev", "test")},
        "slot 5 re-chosen (primary)": {sp: reselect(sp, 1) for sp in ("dev", "test")},
        "slots 4-5 re-chosen (reference)": {sp: reselect(sp, 2) for sp in ("dev", "test")}}
gold_groups = [[{(a[2], a[3]) for a in g} for g in row.evidence] if row.label.upper() != "NOT ENOUGH INFO" else []
               for row in dev_df.itertuples()]
for name, arm in arms.items():
    complete = [any(g <= set(map(tuple, ev[:5])) for g in gg) for ev, gg in zip(arm["dev"], gold_groups)]
    verifiable = sum(1 for gg in gold_groups if gg)
    print(f"{name}: dev 證據完整 {sum(complete)} / {verifiable}")
out_path = OUTPUT_DIR / "data" / "expanded_evidence_30.json"
out_path.write_text(json.dumps({"dev_ids": list(dev_df["id"]), "test_ids": list(test_df["id"]),
                                "arms": arms}, ensure_ascii=False), encoding="utf-8")
print("寫出", out_path)
'''
cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": EXPAND.strip("\n").splitlines(keepends=True)})
cells[0]["source"] = """# CFEVER：Submission 30 — 擴大證據候選句（只改輸出的證據，不改標籤）

29e 的 dev 中，標籤正確但證據不完整的 79 題：68 題只缺 1 句，其中 38 題的那一句不在任何既有候選清單中。本次擴大候選句
（第一輪排名 21–60、5 句輸出句的前後 2 行、輸出頁面的前 3 行），用 20c 的條件式 re-ranker 評分；
**事先固定**：保留 20c 的前 4 句，第 5 句改為 20c 第二輪候選句∪新候選句中條件式分數最高者。參考：第 4、5 句都重選。
""".splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook | {"cells": cells}, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
