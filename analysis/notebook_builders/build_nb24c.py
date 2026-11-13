# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission24c.ipynb.

Submission 24c: minimal contrast triplets for REFUTES vs NEI (VitaminC's principle, Schuster et al., NAACL 2021).
The largest error is REFUTES -> NEI (166 dev claims, 138 with the full proof): the evidence states a *different value*,
and the models answer "not enough info". Our synthetic NEI (proof removed) teaches "detail not in the evidence -> NEI".
For up to 3,000 SUPPORTS training claims, three examples that differ only in what decides the label:
  - SUPPORTS: the claim with its gold evidence (as usual);
  - REFUTES:  the claim with one detail changed, same gold evidence (the evidence now states a different value);
  - NEI:      the claim with the gold sentences removed (reranker's top non-gold sentences).
Edits, tried in this order: (1) swap a linked entity: a hyperlink text in the gold sentence that appears in the claim
is replaced by another hyperlink text from the same page that is not in any gold sentence, has the same last character
(a cheap "same kind" check, e.g. ...市 -> ...市) and similar length; (2) change a number (perturb_number); (3) antonym.
Group U = 22's recipe (H), N's data + the triplets (+3,000 per class, classes stay balanced), seed 2030 (same as H).
Final (predeclared): 22's final + U. Reference: U replacing H, U alone, H alone. Upload rule: dynamic.
Code cells come from the 22 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb24c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission24c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-24c"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'U_PREFIX = "sub24c"                # U 組（本次）：H 方式、N 組的資料＋對照三元組、seed 2030（與 H 組相同）\n'
                  'TRIPLETS = 3000                    # 事先固定：最多 3,000 個 supports claim 做成三元組')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB24C_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, U_PREFIX = 240, "submission-24c-smoke", "sub24csmokeN", "sub24csmokeP", "sub24csmoke"\n'
                  '    TRIPLETS = 30')

UDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 對照三元組：同一個 supports claim 做成三筆只差在「決定標籤的地方」的資料（supports／refutes／NEI）。
# 先讀取標準證據頁面的超連結（wiki_pages.jsonl 每一句後面的「連結文字、目標頁面」）。
train_rows = [(i, row, find_gold_group(row)) for i, row in enumerate(train_df.reset_index(drop=True).itertuples())
              if row.label.upper() == "SUPPORTS"]
train_rows = [(i, row, g) for i, row, g in train_rows if g is not None]
gold_pages = {item[2] for _, _, g in train_rows for item in g}
page_links = {}   # 頁面 → {句子編號: [(連結文字, 目標頁面)]}
with Path("wiki_pages.jsonl").open(encoding="utf-8") as file:
    for line in file:
        page = json.loads(line)
        if page["id"] not in gold_pages:
            continue
        links = {}
        for raw in page["lines"].split("\n"):
            parts = raw.split("\t")
            if parts[0].isdigit() and len(parts) > 3:
                links[int(parts[0])] = list(zip(parts[2::2], parts[3::2]))
        page_links[page["id"]] = links

def swap_linked_entity(claim, group, rng):
    """把 claim 中出現、且是標準證據句超連結文字的實體，換成同一頁的另一個連結實體（最後一個字相同、長度相近、不在標準證據句中）。"""
    gold_text = "".join(page_sentences[item[2]][item[3]] for item in group)
    mentioned = [(a, t) for item in group for a, t in page_links.get(item[2], {}).get(item[3], []) if len(a) >= 2 and a in claim]
    if not mentioned:
        return None
    anchor, target = rng.choice(mentioned)
    pool = {a for item in group for links in page_links.get(item[2], {}).values() for a, t in links
            if len(a) >= 2 and t != target and a[-1] == anchor[-1] and abs(len(a) - len(anchor)) <= 2
            and a not in gold_text and a not in claim and anchor not in a and a not in anchor}
    if not pool:
        return None
    return claim.replace(anchor, rng.choice(sorted(pool)), 1)

urng = random.Random(SEED + 4)
triplets, kinds = [], collections.Counter()
for i, row, group in urng.sample(train_rows, len(train_rows)):
    if len(triplets) >= TRIPLETS:
        break
    edited, kind = None, None
    for name, rule in (("連結實體", swap_linked_entity), ("數字", perturb_number), ("反義詞", swap_antonym)):
        edited = rule(row.claim, group, urng)
        if edited and edited != row.claim:
            kind = name
            break
    if kind is None:
        continue
    ranked = train_ranked[i]
    all_gold = {(item[2], item[3]) for g in row.evidence for item in g}
    no_gold = [e for e in ranked if tuple(e) not in all_gold][:EVIDENCE_TOP_K]
    if not no_gold:
        continue
    gold_context = build_context(gold_first_evidence(group, ranked))
    triplets.append((row.claim, edited, gold_context, build_context(no_gold)))
    kinds[kind] += 1
u_claims, u_contexts, u_targets = list(nei_claims), list(nei_contexts), list(nei_targets)
for claim, edited, gold_context, nei_context in triplets:
    u_claims += [claim, edited, claim]
    u_contexts += [gold_context, gold_context, nei_context]
    u_targets += [label_to_id["SUPPORTS"], label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]]
print(f"對照三元組：{len(triplets)} 組（改法：{dict(kinds)}）→ U 組訓練筆數 {len(u_claims)}",
      dict(collections.Counter(labels[t] for t in u_targets)))
for claim, edited, gold_context, _ in triplets[:4]:
    print("  ", claim, "→", edited, "｜證據：", gold_context[:80], "…")
'''

LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'LLM_RUNS.append(("U", CHOSEN_RECIPE, U_PREFIX, CLS_SEED, u_claims, u_contexts, u_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "U", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'PRIMARY = f"submission 24c（本次，{ENCODER}＋L＋M＋{V}＋P＋U）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "PU",
        f"U 取代 {V}（參考）": ENCODER + "LMUP", "U 單獨": "U", f"{V} 單獨": V}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("U", V):')
EVAL_CELL = swap(EVAL_CELL, '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 24c — refutes 與 NEI 的對照三元組（U 組）

最大的錯誤是 refutes 判成 NEI（dev 166 題，其中 138 題證據完整）：證據寫的是**另一個值**，模型卻回答「資訊不足」。
我們合成的 NEI（移除證明句）教模型「claim 的細節不在證據裡 → NEI」，而真正的 refutes 表面上也一樣。

本次對最多 3,000 個 supports claim，各做三筆**只差在決定標籤之處**的資料（VitaminC 的對照原則）：

| 標籤 | claim | 證據 |
|---|---|---|
| supports | 原本的 claim | 標準證據 |
| refutes | 改掉一個細節（連結實體／數字／反義詞） | **同樣的**標準證據（證據寫的是另一個值） |
| NEI | 原本的 claim | 移除標準證據句（re-ranker 的其他句子） |

**事先固定**：U 組＝H 方式、N 組的資料＋這些三元組（每類各多 3,000 筆，仍然平衡）、seed 2030（與 H 組相同）。
最終預測＝submission 22 的最終預測＋U 組。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；U 組兩個模型依序訓練，約 3 小時。`SUB24C_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋對照三元組")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(UDATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：U 組新訓練；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 24c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上以 supports／refutes／NEI 對照三元組額外訓練的 LoRA mini LLM（U 組），證據沿用 submission 20c。

## References

- Schuster, Fisch & Barzilay, *Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence*, NAACL 2021。
- Lin et al., *CFEVER*, AAAI 2024；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
