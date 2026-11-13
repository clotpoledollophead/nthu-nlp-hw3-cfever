# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission22b.ipynb.

Submission 22b: a non-Qwen LLM group F (baidu/ERNIE-4.5-0.3B-PT, tencent/Hunyuan-0.5B-Instruct; both under 1B and
supported natively by transformers) trained with the predeclared best recipe (22's choice), N's data, seed 2030, on
20c's evidence. Different model families make different mistakes; the last big jump (sub 20, +19) came from adding
a new family. Each model uses the same Chinese question wrapped in its own chat template (built from its tokenizer).
Final (predeclared): submission 22's final + F. 22b trains F first, then waits for 22 to finish and reads P's cache.
Code cells come from the 22 builder's output (built to a temp file) with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb22b.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission22b.ipynb")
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
PARAM_CELL = swap(PARAM_CELL, 'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # 預設用第一張 GPU；排程會依空出來的 GPU 設定',
                  'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU（submission 22 用第一張）')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-22b"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'F_PREFIX = "sub22b"                # F 組（本次）：其他模型家族，選出的訓練方式、N 組的資料、seed 2030\n'
                  'F_MEMBERS = [("baidu/ERNIE-4.5-0.3B-PT", 2e-4), ("tencent/Hunyuan-0.5B-Instruct", 2e-4)]   # 皆小於 1B；transformers 原生支援')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB22B_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, F_PREFIX = 240, "submission-22b-smoke", "sub22bsmokeN", "sub22bsmokeP", "sub22bsmoke"')

# ---- LLM cell ----
LLM_CELL = swap(LLM_CELL, "run_probs = {}\n", '''QWEN_PARTS = (PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX)
_example = PROMPT_PREFIX + "⟦E⟧" + PROMPT_MIDDLE + "⟦C⟧" + PROMPT_SUFFIX
USER_TEMPLATE = _example[len("<|im_start|>user\\n"):_example.index("<|im_end|>")]   # 與 Qwen 相同的中文題目（含 ⟦E⟧、⟦C⟧ 兩個位置）
def prompt_parts(model_name):
    """回傳 (prefix, middle, suffix)：同一個中文題目，包在各模型自己的對話模板裡（關閉 thinking）。"""
    if model_name.startswith("Qwen/"):
        return QWEN_PARTS
    tok_ = AutoTokenizer.from_pretrained(model_name)
    messages = [{"role": "user", "content": USER_TEMPLATE}]
    try:
        text = tok_.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok_.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    before, rest = text.split("⟦E⟧")
    middle, after = rest.split("⟦C⟧")
    return before, middle, after
run_probs = {}
''')
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("F", CHOSEN_RECIPE, F_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次：其他模型家族\n'
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）')
LLM_CELL = swap(LLM_CELL,
                "    llm_probs = run_probs.setdefault(run_group, {})\n    for model_name, learning_rate in LLM_MEMBERS:\n",
                "    llm_probs = run_probs.setdefault(run_group, {})\n"
                "    if run_group == \"P\" and not SMOKE:   # submission 22 的 P 組：等 22 跑完後讀取它的快取\n"
                "        while find_output(\"submission-22-dev-diagnostics.json\") is None:\n"
                "            print(\"等待 submission 22 完成…\", flush=True)\n"
                "            time.sleep(300)\n"
                "    for model_name, learning_rate in (F_MEMBERS if run_group == \"F\" else LLM_MEMBERS):\n"
                "        PROMPT_PREFIX, PROMPT_MIDDLE, PROMPT_SUFFIX = prompt_parts(model_name)   # 各模型的對話模板\n")
LLM_CELL = swap(LLM_CELL,
                '            user_text = example[len("<|im_start|>user\\n"):example.index("<|im_end|>")]\n'
                '            assert tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,\n',
                '            user_text = example[len("<|im_start|>user\\n"):example.index("<|im_end|>")] if model_name.startswith("Qwen/") else None\n'
                '            assert not model_name.startswith("Qwen/") or tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,\n')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "F", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

# ---- evaluation: 22's final + F ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'PRIMARY = f"submission 22b（本次，{ENCODER}＋L＋M＋{V}＋P＋F）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "PF",
        f"{ENCODER}＋L＋M＋{V}＋F（不含 P）": ENCODER + "LM" + V + "F", "F 單獨": "F", "P 單獨": "P"}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("F", "P", V):')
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
# CFEVER：Submission 22b — 其他家族的 mini LLM（ERNIE、Hunyuan）

目前六個 LLM 成員都是 Qwen。上一次明顯的進步（submission 20，+19 strict）來自加入一個新的模型家族；
20e 之後各種同家族的改變都在 2330±5 之間（修正與變錯各約 25 題），像是在重新排列同一批邊緣的 claim。
不同家族的模型（不同的預訓練資料與 tokenizer）錯誤較不相關，平均時較可能帶來新的資訊。

本次：

1. **F 組**：`baidu/ERNIE-4.5-0.3B-PT`（約 0.36B）與 `tencent/Hunyuan-0.5B-Instruct`（約 0.54B），皆小於 1B、transformers 原生支援。
   訓練方式為 submission 22 事先固定選出的方式（成對比較最好者）、N 組的資料（「部分證據 → NEI」）、seed 2030，在 20c 的證據上推論。
   題目與 Qwen 相同（中文、A／B／C 選擇題），包在各模型自己的對話模板裡（關閉 thinking）。
2. **最終預測（事先固定）**：submission 22 的最終預測＋F 組。22b 先訓練 F 組，再等 submission 22 跑完、讀取它的 P 組快取。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。達標時本次成為新的目前最佳。
""")
md("""
## 1. 套件與參數

單張 24 GB GPU（預設第二張）。F 組兩個模型依序訓練，約 1.5–2.5 小時；之後等待 submission 22 完成。`SUB22B_SMOKE=1` 是快速測試。
""")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）")
code(RECIPE_CELL)
code(PARTIAL_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：F 組新訓練；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 22b

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上其他家族的 LoRA mini LLM（ERNIE-4.5-0.3B、Hunyuan-0.5B），以同樣的資料與訓練方式在 20c 的證據上推論。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Baidu ERNIE Team, *ERNIE 4.5 Technical Report*, 2025；模型 `baidu/ERNIE-4.5-0.3B-PT`（Apache-2.0，由 Hugging Face 在程式中下載）。
- Tencent Hunyuan Team；模型 `tencent/Hunyuan-0.5B-Instruct`（由 Hugging Face 在程式中下載）。
- Wang, Aitchison & Rudolph, *LoRA ensembles for large language model fine-tuning*, arXiv:2310.00035；Hu et al., *LoRA*, ICLR 2022。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM 是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
