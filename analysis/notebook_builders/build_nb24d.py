# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission24d.ipynb (hard distractors before the gold evidence; derived from build_nb23.py).

Submission 23: train an LLM group on evidence in shuffled page order.
22f showed the LLM members depend on the proof coming first: reversing the evidence page order changed about 1,000 of
~2,600 changeable dev predictions per model, mostly to NEI. The training recipe always puts gold sentences first
(gold_first_evidence). Re-ordering training evidence by reranker rank would change only 4.8% of training contexts
(the train rerankers put gold first for 87% of claims), so instead each training context's pages are put in a random
(seeded) order; sentences inside a page keep their order. The model must find the proof wherever it is.
Group O = 22's chosen recipe (H), N's data with shuffled page order, seed 2030 (same as H): O vs H isolates the order.
Test-time evidence is unchanged (rank order).
Final (predeclared): 22's final + O. Upload rule: dynamic (current_best.json + 15).
Code cells come from the 22 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb23.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission24d.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-24d"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'O_PREFIX = "sub24d"                # Z 組（本次）：選出的訓練方式、N 組的資料但「困難的干擾句」放在標準證據之前、seed 2030（與 H 組相同）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB24D_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, O_PREFIX = 240, "submission-24d-smoke", "sub24dsmokeN", "sub24dsmokeP", "sub24dsmoke"')

# ---- O group's training data (new cell after the partial-NEI cell) ----
ODATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# Z 組的訓練資料：與 N 組逐筆相同（claim、標籤），只改 supports／refutes 的證據組法（「困難的干擾句」）：
#   一半的資料（固定 seed）把 1–2 句 re-ranker 排最前面的非標準證據句（前 5 名內，排除與標準證據句字元重疊 > 0.8 的近似重複句）
#   放在標準證據「之前」，其餘位置從第 5–20 名隨機補齊；另一半與原本相同（標準證據在前）。
_plain_gold_first = gold_first_evidence
HARD_FRACTION, NEAR_DUP = 0.5, 0.8

def char_jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))

def hard_gold_evidence(group, ranked):
    rng = random.Random(f"{SEED}-hard-" + json.dumps(group, ensure_ascii=False))
    if rng.random() >= HARD_FRACTION:
        return _plain_gold_first(group, ranked)
    gold = _plain_gold_first(group, ranked)[:len({(item[2], item[3]) for item in group})]
    gold = [g for g in gold if tuple(g) in {(item[2], item[3]) for item in group}]
    gold_text = [page_sentences[p][s] for p, s in gold]
    others = [e for e in ranked if e not in gold and not any(char_jaccard(page_sentences.get(e[0], {}).get(e[1], ""), t) > NEAR_DUP for t in gold_text)]
    hard = others[:5][:rng.choice([1, 2])]
    rest_pool = [e for e in others[5:20]]
    rng.shuffle(rest_pool)
    rest = (rest_pool + [e for e in others[:5] if e not in hard])[:max(0, EVIDENCE_TOP_K - len(gold) - len(hard))]
    return (hard + gold + rest)[:max(EVIDENCE_TOP_K, len(gold))]

gold_first_evidence = hard_gold_evidence   # build_training 內部用全域的 gold_first_evidence
try:
    o_claims, o_contexts, o_targets = build_training(train_df, train_ranked, partial_nei=True)
finally:
    gold_first_evidence = _plain_gold_first
if TRAIN_LIMIT:   # 與 N 組相同的抽樣
    picked = random.Random(SEED).sample(range(len(o_claims)), TRAIN_LIMIT)
    o_claims, o_contexts, o_targets = ([column[j] for j in picked] for column in (o_claims, o_contexts, o_targets))
assert o_claims == nei_claims and o_targets == nei_targets, "Z 組的 claim／標籤必須與 N 組逐筆相同"
changed = sum(a != b for a, b in zip(o_contexts, nei_contexts))
print(f"Z 組訓練筆數：{len(o_claims)}；證據與 N 組不同：{changed} 筆（{changed / len(o_claims):.1%}）")
'''

# ---- LLM cell: P from cache, O new ----
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'LLM_RUNS.append(("Z", CHOSEN_RECIPE, O_PREFIX, CLS_SEED, o_claims, o_contexts, o_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（只在 20c 證據上推論）')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "Z", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

# ---- evaluation: 22's final + O ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'PRIMARY = f"submission 24d（本次，{ENCODER}＋L＋M＋{V}＋P＋Z）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "PZ",
        f"Z 取代 {V}（參考）": ENCODER + "LMZP", "Z 單獨": "Z", f"{V} 單獨": V}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("Z", V):')
EVAL_CELL = swap(EVAL_CELL, '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')
# 順序敏感度（診斷）：O 組與 H 組在「頁面反轉」的 dev 證據上的預測改變幾題，需另外推論，這裡不做；只比較兩組在一般順序上的表現。

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 24d — 困難的干擾句放在標準證據之前（Z 組）

原本的訓練資料總是把標準證據放在第一個，干擾句也多半在後面、容易分辨（22f 顯示模型依賴「答案在最前面」）。
EMNLP 2024（2024.emnlp-main.507）：訓練資料中干擾內容的比例提高（到 50%），模型越能忽略干擾內容。

**事先固定**：

1. **Z 組**：submission 22 選出的訓練方式（H）、N 組的資料（claim／標籤逐筆相同）、seed 2030（與 H 組相同）。
   一半的 supports／refutes 資料（固定 seed）：1–2 句 re-ranker 排前 5 名的非標準證據句（排除與標準證據句字元重疊 > 0.8 的近似重複句）
   放在標準證據之前，其餘位置從第 5–20 名隨機補齊；另一半不變。測試時的證據不變。
2. **最終預測**：submission 22 的最終預測＋Z 組。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("""
## 1. 套件與參數

單張 24 GB GPU；Z 組兩個模型依序訓練，約 2.5 小時。`SUB24D_SMOKE=1` 是快速測試（N、P、O 組只用 240 筆訓練資料）。
""")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋Z 組（困難的干擾句）")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(ODATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：Z 組新訓練；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 24d

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上以「證據頁面順序打亂」的訓練資料訓練的 LoRA mini LLM（O 組），證據沿用 submission 20c。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Tang et al., *Found in the Middle: Permutation Self-Consistency*, NAACL 2024（順序偏差；submission 22f 的測試時平均失敗，本次改在訓練時處理）。
- Wang, Aitchison & Rudolph, *LoRA ensembles for large language model fine-tuning*, arXiv:2310.00035；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
