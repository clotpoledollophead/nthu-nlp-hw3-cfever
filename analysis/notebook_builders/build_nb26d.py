# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission26d.ipynb (24b's pointer on 24e's warm-up without neutral).

Submission 24b: "point at the proof, then answer", on top of sub 24's OCNLI warm-up.
Group Q = sub 24's recipe (H + OCNLI warm-up), N's data, seed 2030, plus:
  - the evidence sentences are numbered in the prompt ([1] ... [5]);
  - a second small head (ptr_head, 6 outputs: none / sentence 1..5) on the same final hidden state is trained to name
    the first gold proof sentence (none for NEI examples), with loss = label CE + POINTER_WEIGHT x pointer CE.
Joint evidence + verdict training (as in strong FEVER systems) forces the model to locate the claim's detail before it
answers. The gold proof sentences are already annotated in train, so no new data is needed. At test time only the label
head is read (evidence numbered the same way). The pointer head is not used in the warm-up.
Final (predeclared): 22's final + Q. Reference: Q replacing H, Q alone, H alone. Upload rule: dynamic.
Code cells come from the 24 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb24b.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission26d.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb24.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb24e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, OCNLI_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-24e"', 'EXPERIMENT_TAG = "submission-26d"')
PARAM_CELL = swap(PARAM_CELL, 'W_PREFIX = "sub24e"                # W 組（本次；只用 OCNLI 的 entailment、contradiction）：H 方式＋先在 OCNLI 上 warm-up 1 epoch、N 組的資料、seed 2030（與 H 組相同）',
                  'V_PREFIX = "sub26d"                # Q 組（本次）：24e 的方式（H＋只用 entailment／contradiction 的 OCNLI warm-up）＋證據句編號＋「指出證明句」的第二個輸出層、seed 2030\n'
                  'POINTER_WEIGHT = 0.5               # 事先固定：指出證明句的 loss 權重\n'
                  'HEADS = {"H": ["cls_head"], "HN": ["cls_head"], "HNP": ["cls_head", "ptr_head"]}   # 各訓練方式需要存下的輸出層')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB24E_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB26D_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX = 240, "submission-24e-smoke", "sub24esmokeN", "sub24esmokeP", "sub24esmoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, V_PREFIX = 240, "submission-26d-smoke", "sub26dsmokeN", "sub26dsmokeP", "sub26dsmoke"')

# ---- V group's data: numbered contexts + pointer targets (new cell after the OCNLI cell) ----
VDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# Q 組的資料：與 N 組逐筆相同（claim、證據句、標籤），只是證據句加上編號 [1]…，並記錄第一個標準證明句的編號（NEI 為 0＝無）。
def numbered_context(evidence):
    """與 build_context 相同的排列（同一頁放在一起、依句子編號），每一句前面加上 [k]；回傳 (文字, [(頁面, 句子編號)…依顯示順序])。"""
    parts, order = [], []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        texts = []
        for sid in sentence_ids:
            order.append((page, sid))
            texts.append(f"[{len(order)}]" + page_sentences[page][sid])
        parts.append(base_title(page) + "：" + " ".join(texts))
    return " ".join(parts), order

_plain_build_context, _plain_gold_first = build_context, gold_first_evidence
current_gold = set()
pointer_of = {}   # 編號後的 context → 第一個標準證明句的編號（沒有則 0）
def gold_first_recording(group, ranked):
    current_gold.clear()
    current_gold.update((item[2], item[3]) for item in group)
    return _plain_gold_first(group, ranked)
def numbered_build_context(evidence):
    text, order = numbered_context(evidence)
    pointer_of[text] = next((k + 1 for k, key in enumerate(order) if key in current_gold and k < 5), 0)
    current_gold.clear()
    return text

build_context, gold_first_evidence = numbered_build_context, gold_first_recording
try:
    v_claims, v_contexts, v_targets = build_training(train_df, train_ranked, partial_nei=True)
finally:
    build_context, gold_first_evidence = _plain_build_context, _plain_gold_first
nei_id = label_to_id["NOT ENOUGH INFO"]
v_pointers = [0 if t == nei_id else pointer_of[x] for x, t in zip(v_contexts, v_targets)]
if TRAIN_LIMIT:   # 與 N 組相同的抽樣
    picked = random.Random(SEED).sample(range(len(v_claims)), TRAIN_LIMIT)
    v_claims, v_contexts, v_targets, v_pointers = ([column[j] for j in picked] for column in (v_claims, v_contexts, v_targets, v_pointers))
assert v_claims == nei_claims and v_targets == nei_targets, "Q 組的 claim／標籤必須與 N 組逐筆相同"
verifiable = [p for p, t in zip(v_pointers, v_targets) if t != nei_id]
print(f"Q 組訓練筆數：{len(v_claims)}；supports／refutes 中有指出證明句的：{sum(p > 0 for p in verifiable)}／{len(verifiable)}；"
      f"編號分布：{dict(sorted(collections.Counter(v_pointers).items()))}")
print("範例：", v_contexts[0][:150], "…", "→ 證明句", v_pointers[0])
# 測試時：同樣編號的 20c 證據（只讀標籤）
v_dev_contexts = [numbered_context(e)[0] for e in dev_evidence_20c]
v_test_contexts = [numbered_context(e)[0] for e in test_evidence_20c]
inference_fingerprint_v = fingerprint("sub20c numbered", list(dev_df["claim"]), v_dev_contexts, list(test_df["claim"]), v_test_contexts)
V_INPUTS = [("dev", dev_df, v_dev_contexts), ("test", test_df, v_test_contexts)]
RECIPE_FP["HNP"] = RECIPE_FP["HN"] + ("pointer head", POINTER_WEIGHT, "numbered sentences", fingerprint(v_pointers))
'''

# ---- LLM cell ----
LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, epochs=None):",
                "def answer_and_pointer(model, input_ids, attention):\n"
                "    \"\"\"Q 組：同一個最後位置的 hidden state，分別經過標籤層與「指出證明句」層。\"\"\"\n"
                "    base = model.get_base_model() if hasattr(model, \"get_base_model\") else model\n"
                "    hidden = base.model(input_ids=input_ids, attention_mask=attention).last_hidden_state[:, -1]\n"
                "    return base.cls_head(hidden), base.ptr_head(hidden)\n\n"
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, epochs=None, pointers=None):")
LLM_CELL = swap(LLM_CELL,
                "            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
                "                logits = answer_logits(model, input_ids, attention, answer_ids)\n",
                "            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):\n"
                "                if pointers is not None:\n"
                "                    logits, ptr_logits = answer_and_pointer(model, input_ids, attention)\n"
                "                else:\n"
                "                    logits = answer_logits(model, input_ids, attention, answer_ids)\n")
LLM_CELL = swap(LLM_CELL,
                "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n",
                "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)\n"
                "            if pointers is not None:   # Q 組：加上「指出證明句」的 loss\n"
                "                batch_pointers = torch.tensor([pointers[i] for i in batch_ids], device=device)\n"
                "                loss = loss + POINTER_WEIGHT * torch.nn.functional.cross_entropy(ptr_logits.float(), batch_pointers)\n")
LLM_CELL = swap(LLM_CELL, '{"modules_to_save": ["cls_head"], "exclude_modules": ["cls_head"]} if run_recipe in ("H", "HN") else {}',
                '{"modules_to_save": HEADS[run_recipe], "exclude_modules": HEADS[run_recipe]} if run_recipe in HEADS else {}')
LLM_CELL = swap(LLM_CELL, 'if run_recipe in ("H", "HN"):', 'if run_recipe in HEADS:')
marker = "model.cls_head.weight.copy_(model.lm_head.weight[letter_ids])"
pos = LLM_CELL.index(marker)
indent = LLM_CELL[LLM_CELL.rindex("\n", 0, pos) + 1:pos]
LLM_CELL = swap(LLM_CELL, indent + marker,
                indent + marker + "\n"
                + indent[:-4] + 'if run_recipe == "HNP":   # Q 組：「指出證明句」的輸出層（無／第 1–5 句）\n'
                + indent[:-4] + '    model.ptr_head = torch.nn.Linear(model.lm_head.in_features, 6, bias=False).to(device)')
LLM_CELL = swap(LLM_CELL, 'if run_recipe == "HN" and not', 'if run_recipe in ("HN", "HNP") and not')
LLM_CELL = swap(LLM_CELL, ' if run_recipe == "R" else {}))',
                ' if run_recipe == "R" else {}),\n'
                '                                  **({"pointers": v_pointers} if run_recipe == "HNP" else {}))')
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("W", "HN", W_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次',
                'LLM_RUNS.append(("Q", "HNP", V_PREFIX, CLS_SEED, v_claims, v_contexts, v_targets, inference_fingerprint_v, V_INPUTS))   # 本次')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "W"', 'assert SMOKE or run_group == "Q"')

# ---- evaluation: 22's final + Q ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 24e（本次，{ENCODER}＋L＋M＋{V}＋P＋W）"', 'PRIMARY = f"submission 26d（本次，{ENCODER}＋L＋M＋{V}＋P＋Q）"')
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY: ENCODER + "LM" + V + "PW",\n        f"W 取代 {V}（參考）": ENCODER + "LMWP", "W 單獨": "W"',
                 'PRIMARY: ENCODER + "LM" + V + "PQ",\n        f"Q 組取代 {V}（參考）": ENCODER + "LMQP", "Q 組單獨": "Q"')
EVAL_CELL = swap(EVAL_CELL, 'for g in ("W", V):', 'for g in ("Q", V):')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 26d — 先指出證明句，再回答（Q 組，建立在 24e 不含 neutral 的 OCNLI warm-up 上）

結合兩個各自有幫助的部分：24e 的 warm-up 不用 neutral（相對於 24，refutes→NEI 204 → 192），以及 24b 的「指出證明句」（相對於 24 的 warm-up，證據完整卻判 NEI 241 → 223）。


模型常常拿到了完整的證據卻判 NEI：它不必先找到 claim 提到的細節就能回答。本次讓模型同時學兩件事：
**哪一句是證明**，以及**標籤**。證據句加上編號 [1]…[5]；同一個最後位置的 hidden state 接兩個輸出層：
標籤層（與 H 相同）與「指出證明句」層（無／第 1–5 句）。標準證明句在 train 中已有標註，不需要新的資料。

**事先固定**：

1. **Q 組**：submission 24 的方式（H＋OCNLI warm-up 1 epoch）、N 組的資料、seed 2030；證據句編號；
   loss＝標籤的 cross-entropy＋0.5 ×「指出證明句」的 cross-entropy（NEI 的目標為「無」）。測試時只讀標籤層。
2. **最終預測**：submission 22 的最終預測＋Q 組。參考：V 取代 H、V 單獨、H 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；Q 組兩個模型依序訓練（各含 OCNLI warm-up），約 3–4 小時。`SUB24B_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋OCNLI＋Q 組的編號證據與證明句目標")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(OCNLI_CELL)
code(VDATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：Q 組新訓練（先 OCNLI、再 CFEVER＋指出證明句）；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 26d

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上一組先在 OCNLI 上 warm-up、再在 CFEVER 上同時學「指出證明句」與標籤的 LoRA mini LLM（Q 組），證據沿用 submission 20c。

## References

- Yin & Roth, *TwoWingOS: A Two-Wing Optimization Strategy for Evidential Claim Verification*, EMNLP 2018（證據與標籤的聯合訓練）。
- Hu et al., *OCNLI*, Findings of EMNLP 2020；Lin et al., *CFEVER*, AAAI 2024；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
