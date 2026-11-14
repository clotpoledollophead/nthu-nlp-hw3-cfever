# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build the submission 26 / 26b / 26c notebooks (methods aimed at REFUTES -> NEI).

  python analysis/notebook_builders/build_nb26.py --variant 26|26b|26c [--force] [--out PATH]

All three add one new LoRA group trained like H (22's chosen recipe, N's data, seed 2030), so each is compared with H.
  26  (group E): mark claim details the evidence does not contain. Maximal runs of claim characters not covered by any
       character bigram of the evidence are wrapped in 【】 (training and test). In a REFUTES claim the marked detail
       usually has a competing value in the evidence; in an NEI claim the evidence says nothing about it.
       Final (predeclared): 22 + E.
  26b (group G): up-weight the real REFUTES claims. Per-example loss weights: real REFUTES 2x synthetic REFUTES,
       scaled so the REFUTES class keeps its total weight (real 1.218, synthetic 0.609, others 1). Final: 22 + G.
  26c (group X): a REFUTES-vs-NEI specialist trained only on N's REFUTES and NEI examples. Wherever 22's ensemble has
       REFUTES and NEI as its top two classes, the specialist decides between them (the two probabilities are
       reordered to match the specialist). Final: 22 with that override.
Upload rule: dynamic (current_best.json + 15). Code cells come from the 22 builder's output with checked string edits.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "26"
assert VARIANT == "26", "26b/26c variants of this builder were dropped before running (26b is now build_nb26b.py)"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{VARIANT}.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


G = {"26": "E", "26b": "G", "26c": "X"}[VARIANT]
TAG = f"submission-{VARIANT}"
PREFIX = f"sub{VARIANT}"
SMOKE_ENV = f"SUB{VARIANT.upper()}_SMOKE"

PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', f'EXPERIMENT_TAG = "{TAG}"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  f'G_PREFIX = "{PREFIX}"   # {G} 組（本次）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', f'SMOKE = os.environ.get("{SMOKE_ENV}") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  f'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, G_PREFIX = 240, "{TAG}-smoke", "{PREFIX}smokeN", "{PREFIX}smokeP", "{PREFIX}smoke"')

# ---- the new group's data ----
if VARIANT == "26":
    GDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# E 組：把 claim 中「證據裡找不到」的細節用【】標出來（訓練與測試都一樣）。
# claim 的某個字被「涵蓋」＝它與前一個或後一個字組成的兩字片段出現在證據中；連續沒被涵蓋的字（不含標點、空白）標成一段。
PUNCT = set("，。、；：「」『』（）《》〈〉！？　 ,.;:!?()[]{}-—…·'\"")
def mark_unmatched(claim, context):
    bigrams = {context[k:k + 2] for k in range(len(context) - 1)}
    covered = [False] * len(claim)
    for k in range(len(claim) - 1):
        if claim[k:k + 2] in bigrams:
            covered[k] = covered[k + 1] = True
    out, k = [], 0
    while k < len(claim):
        if covered[k] or claim[k] in PUNCT:
            out.append(claim[k]); k += 1
            continue
        j = k
        while j < len(claim) and not covered[j] and claim[j] not in PUNCT:
            j += 1
        out.append("【" + claim[k:j] + "】"); k = j
    return "".join(out)

g_claims = [mark_unmatched(c, x) for c, x in zip(nei_claims, nei_contexts)]
g_contexts, g_targets = list(nei_contexts), list(nei_targets)
G_WEIGHTS = None
marked = sum("【" in c for c in g_claims)
print(f"E 組：{marked}／{len(g_claims)} 筆 claim 有標記")
for c in g_claims[:4]:
    print("  ", c)
G_INPUTS = [(split, data.assign(claim=[mark_unmatched(c, x) for c, x in zip(data["claim"], ctx)]), ctx)
            for split, data, ctx in [("dev", dev_df, dev_contexts_20c), ("test", test_df, test_contexts_20c)]]
G_INFERENCE_FP = fingerprint("marked claims", inference_fingerprint_20c)
RECIPE_FP["HG"] = RECIPE_FP["H"] + ("mark unmatched claim spans with 【】",)
'''
elif VARIANT == "26b":
    GDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# G 組：真正的 refutes（原始資料）在 loss 中的權重是合成 refutes 的 2 倍；refutes 這一類的總權重不變（類別比例不變）。
refutes_id = label_to_id["REFUTES"]
train_claim_set = set(train_df["claim"])
real = [t == refutes_id and c in train_claim_set for c, t in zip(nei_claims, nei_targets)]
synthetic = [t == refutes_id and c not in train_claim_set for c, t in zip(nei_claims, nei_targets)]
n_real, n_syn = sum(real), sum(synthetic)
w_syn = (n_real + n_syn) / (2 * n_real + n_syn)
G_WEIGHTS = [2 * w_syn if r else w_syn if s else 1.0 for r, s in zip(real, synthetic)]
g_claims, g_contexts, g_targets = list(nei_claims), list(nei_contexts), list(nei_targets)
print(f"G 組：真正的 refutes {n_real} 筆（權重 {2 * w_syn:.3f}）、合成 refutes {n_syn} 筆（權重 {w_syn:.3f}）；refutes 總權重 {2 * w_syn * n_real + w_syn * n_syn:.0f}（筆數 {n_real + n_syn}）")
G_INPUTS, G_INFERENCE_FP = N_INPUTS[:2], inference_fingerprint_20c
RECIPE_FP["HG"] = RECIPE_FP["H"] + ("real refutes 2x synthetic, class weight kept", fingerprint([round(w, 6) for w in G_WEIGHTS]))
'''
else:
    GDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# X 組（refutes 與 NEI 的專家）：只用 N 組資料中的 refutes 與 NEI 兩類訓練。
keep = [t in (label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]) for t in nei_targets]
g_claims = [c for c, k in zip(nei_claims, keep) if k]
g_contexts = [x for x, k in zip(nei_contexts, keep) if k]
g_targets = [t for t, k in zip(nei_targets, keep) if k]
G_WEIGHTS = None
print("X 組訓練筆數：", len(g_claims), collections.Counter(labels[t] for t in g_targets))
G_INPUTS, G_INFERENCE_FP = N_INPUTS[:2], inference_fingerprint_20c
RECIPE_FP["HG"] = RECIPE_FP["H"] + ("refutes-vs-NEI specialist",)
'''

# ---- LLM cell: recipe "HG" (H + the variant's change), optional weights ----
LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None):",
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, weights=None):")
LLM_CELL = swap(LLM_CELL, "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n",
                "                if weights is None:\n"
                "                    loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n"
                "                else:\n"
                "                    batch_weights = torch.tensor([weights[i] for i in batch_ids], device=device)\n"
                "                    loss = (torch.nn.functional.cross_entropy(logits.float(), batch_targets, reduction=\"none\") * batch_weights).mean()\n")
LLM_CELL = swap(LLM_CELL, 'run_recipe == "H"', 'run_recipe in ("H", "HG")', count=2)
LLM_CELL = swap(LLM_CELL, ' if run_recipe == "R" else {}))',
                ' if run_recipe == "R" else {}),\n'
                '                                  **({"weights": G_WEIGHTS} if run_recipe == "HG" and G_WEIGHTS is not None else {}))')
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'assert CHOSEN_RECIPE == "H"\n'
                f'LLM_RUNS.append(("{G}", "HG", G_PREFIX, CLS_SEED, g_claims, g_contexts, g_targets, G_INFERENCE_FP, G_INPUTS))   # 本次')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                f'assert SMOKE or run_group == "{G}", f"{{run_group}} 組 {{model_name}} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

# ---- evaluation ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 f'PRIMARY = f"submission {VARIANT}（本次）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
if VARIANT in ("26", "26b"):
    arms = (f'arms = {{REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "P{G}",\n'
            f'        f"{G} 取代 {{V}}（參考）": ENCODER + "LM{G}P", "{G} 單獨": "{G}", f"{{V}} 單獨": V}}\n')
else:
    arms = (f'arms = {{REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "P",   # PRIMARY 在下面改成專家覆寫後的結果\n'
            f'        "{G} 單獨（只有 refutes／NEI）": "{G}", f"{{V}} 單獨": V}}\n')
EVAL_CELL = EVAL_CELL[:start] + arms + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', f'for g in ("{G}", V):')
EVAL_CELL = swap(EVAL_CELL, 'if not SMOKE:\n    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 ('''def specialist_override(split):
    """22 的機率；前兩名是 refutes 與 NEI 的題目，依專家（X 組）決定兩者的順序。"""
    base = group_mean(ENCODER + "LM" + V + "P", split)
    spec = group_mean("X", split)
    out = base.clone()
    top2 = base.topk(2, dim=1).indices
    mask = ((top2 == 1) | (top2 == 2)).all(dim=1)
    hi, lo = base[:, 1:3].max(dim=1).values, base[:, 1:3].min(dim=1).values
    r_wins = spec[:, 1] > spec[:, 2]
    out[mask, 1] = torch.where(r_wins, hi, lo)[mask]
    out[mask, 2] = torch.where(r_wins, lo, hi)[mask]
    return out, int(mask.sum()), int((out.argmax(1) != base.argmax(1)).sum())
_dev_override, n_eligible, n_changed = specialist_override("dev")
hits[PRIMARY], metrics[PRIMARY] = summary(_dev_override)
metrics[PRIMARY]["override"] = {"eligible": n_eligible, "changed": n_changed}
print(f"專家覆寫：dev 前兩名為 refutes／NEI 的題目 {n_eligible}，改變 {n_changed} 題 → strict {metrics[PRIMARY]['strict_hits']}")
''' if VARIANT == "26c" else "")
                 + 'if not SMOKE:\n    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')
if VARIANT == "26c":
    EVAL_CELL = swap(EVAL_CELL, 'dev_probs, test_probs = group_mean(arms[PRIMARY], "dev"), group_mean(arms[PRIMARY], "test")',
                     'dev_probs, test_probs = specialist_override("dev")[0], specialist_override("test")[0]')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


TITLES = {"26": "標出證據裡找不到的 claim 細節（E 組）", "26b": "提高真正 refutes 的權重（G 組）", "26c": "refutes 與 NEI 的專家（X 組）"}
DESCS = {
    "26": "claim 中連續沒被證據的兩字片段涵蓋的字用【】標出（訓練與測試都一樣），例如「SEVENTEEN總共有【3名】成員」。"
          "refutes 的被標記細節通常在證據中有另一個值；NEI 的則完全沒有相關的值。最終預測＝submission 22＋E 組。",
    "26b": "真正的 refutes（原始資料）在 loss 中的權重是合成 refutes（改數字、反義詞）的 2 倍；refutes 這一類的總權重不變。"
           "合成的 refutes 較容易，模型可能把 refutes 學成「明顯的改寫」，而把細微的真正矛盾判成 NEI。最終預測＝submission 22＋G 組。",
    "26c": "只用 N 組資料中的 refutes 與 NEI 訓練一組專家。22 的組合前兩名是 refutes 與 NEI 的題目，由專家決定兩者的順序；其他題目不變。"
           "最終預測＝submission 22 加上這個覆寫。",
}
md(f"""
# CFEVER：Submission {VARIANT} — {TITLES[VARIANT]}

目標：最大的錯誤 refutes → NEI（dev 166 題，多數證據完整）。合成 NEI 的比例（23d、25、25b）只能在 refutes→NEI 與 NEI recall 之間取捨。

**事先固定**：新的一組以 H 方式（submission 22 選出）、N 組的資料、seed 2030 訓練（與 H 組相同），只差在下面的改變。
{DESCS[VARIANT]}

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md(f"## 1. 套件與參數\n\n單張 24 GB GPU，約 2.5–3 小時。`{SMOKE_ENV}=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋本次的改變")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(GDATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md(f"## 5. Mini LLM 分類器：{G} 組新訓練；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md(f"""
# Report — Submission {VARIANT}

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：{DESCS[VARIANT]}

## References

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
