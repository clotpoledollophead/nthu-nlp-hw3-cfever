# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission24e.ipynb.

Submission 24: NLI warm-up for an LLM group (intermediate-task training). NLI (entailment / contradiction / neutral)
is the core skill of reading evidence, and maps directly onto supports / refutes / NEI. In sub 18b, an OCNLI warm-up
for the BERT-style classifiers gave +6 dev strict; it was never tried for the LLM members, which now carry most of
the vote. OCNLI (Hu et al., Findings of EMNLP 2020; ~50k original Chinese NLI pairs) is downloaded in code from
github.com/CLUEbenchmark/OCNLI (as in 18b) and converted to traditional Chinese with OpenCC.
Group W = 22's chosen recipe (H), N's data, seed 2030 (same as H). The only difference: before the usual CFEVER
training, the LoRA adapter and the 3-way head are trained for 1 epoch on OCNLI with the same prompt
(premise as 證據, hypothesis as 敘述; entailment -> A, contradiction -> B, neutral -> C). W vs H isolates the warm-up.
Final (predeclared): 22's final + W. Reference: W replacing H, W alone, H alone. Upload rule: dynamic.
Code cells come from the 22 builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb24.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission24e.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-24e"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'W_PREFIX = "sub24e"                # W 組（本次；只用 OCNLI 的 entailment、contradiction）：H 方式＋先在 OCNLI 上 warm-up 1 epoch、N 組的資料、seed 2030（與 H 組相同）\n'
                  'OCNLI_URLS = {"train": "https://raw.githubusercontent.com/CLUEbenchmark/OCNLI/main/data/ocnli/train.50k.json",\n'
                  '              "dev": "https://raw.githubusercontent.com/CLUEbenchmark/OCNLI/main/data/ocnli/dev.json"}   # 與 submission 18b 相同\n'
                  'OCNLI_LABELS = {"entailment": "SUPPORTS", "contradiction": "REFUTES", "neutral": "NOT ENOUGH INFO"}\n'
                  'WARMUP_EPOCHS = 1                  # 事先固定：OCNLI warm-up 1 epoch（與 18b 相同）\n'
                  'WARMUP_LABELS = {"entailment", "contradiction"}   # 事先固定：warm-up 不用 neutral（避免強化「無關 → NEI」）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB24E_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX = 240, "submission-24e-smoke", "sub24esmokeN", "sub24esmokeP", "sub24esmoke"')

# ---- OCNLI data (new cell after the partial-NEI cell) ----
OCNLI_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# OCNLI（Hu et al., 2020）：約 5 萬筆原生中文 NLI 資料。第一次執行時從 GitHub 下載（與 submission 18b 相同的網址），轉成繁體。
import opencc
to_traditional = opencc.OpenCC("s2t").convert

def load_ocnli(split):
    path = OUTPUT_DIR / "data" / f"ocnli_{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        import requests
        response = requests.get(OCNLI_URLS[split], timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
        print("已下載 OCNLI", split, "：", OCNLI_URLS[split], "→", path)
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r["label"] in OCNLI_LABELS and r["label"] in WARMUP_LABELS]   # 去掉沒有共識標籤（"-"）與 neutral 的資料
    return ([to_traditional(r["sentence1"]) for r in rows], [to_traditional(r["sentence2"]) for r in rows],
            [label_to_id[OCNLI_LABELS[r["label"]]] for r in rows])

ocnli = {split: load_ocnli(split) for split in ("train", "dev")}
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(ocnli["train"][2])), TRAIN_LIMIT)
    ocnli["train"] = tuple([column[j] for j in picked] for column in ocnli["train"])
    ocnli["dev"] = tuple(column[:TRAIN_LIMIT] for column in ocnli["dev"])
print("OCNLI：", {split: (len(v[2]), dict(collections.Counter(labels[t] for t in v[2]))) for split, v in ocnli.items()})
print("範例：證據＝", ocnli["train"][0][0], "／敘述＝", ocnli["train"][1][0], "→", labels[ocnli["train"][2][0]])
RECIPE_FP["HN"] = RECIPE_FP["H"] + ("OCNLI warm-up", WARMUP_EPOCHS, OCNLI_URLS, fingerprint(ocnli["train"]))
'''

# ---- LLM cell: epochs parameter; recipe "HN" (H + warm-up); W run ----
LLM_CELL = swap(LLM_CELL, "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None):",
                "def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, rdrop_alpha=0.0, batch_size=None, grad_accum=None, epochs=None):")
start, end = LLM_CELL.index("def train_llm("), LLM_CELL.index("def predict_llm(")
body = LLM_CELL[start:end]
assert body.count("LLM_EPOCHS") == 2
body = body.replace("LLM_EPOCHS", "n_epochs")
body = swap(body, "    bs, ga = batch_size or LLM_BATCH_SIZE, grad_accum or LLM_GRAD_ACCUM\n",
            "    bs, ga = batch_size or LLM_BATCH_SIZE, grad_accum or LLM_GRAD_ACCUM\n    n_epochs = epochs or LLM_EPOCHS\n")
LLM_CELL = LLM_CELL[:start] + body + LLM_CELL[end:]
LLM_CELL = swap(LLM_CELL, 'run_recipe == "H"', 'run_recipe in ("H", "HN")', count=2)
LLM_CELL = swap(LLM_CELL, "                ckpt_dir.mkdir(parents=True, exist_ok=True)\n",
                "                ckpt_dir.mkdir(parents=True, exist_ok=True)\n"
                "                if run_recipe == \"HN\" and not (ckpt_dir / \"trainer_state.pt\").exists():   # W 組：先在 OCNLI 上 warm-up（中斷後從 CFEVER 的 checkpoint 接續時不重做）\n"
                "                    print(f\"  OCNLI warm-up：{len(ocnli['train'][2])} 筆，{WARMUP_EPOCHS} epoch\", flush=True)\n"
                "                    model = train_llm(model, tok, encode_prompts(tok, ocnli[\"train\"][1], ocnli[\"train\"][0]), ocnli[\"train\"][2],\n"
                "                                      answer_ids, learning_rate, run_seed, None, epochs=WARMUP_EPOCHS)\n"
                "                    nli_pred = predict_llm(model, tok, encode_prompts(tok, ocnli[\"dev\"][1], ocnli[\"dev\"][0]), answer_ids).argmax(1)\n"
                "                    print(f\"  warm-up 後 OCNLI dev Accuracy：{(nli_pred == torch.tensor(ocnli['dev'][2])).float().mean().item():.4f}\", flush=True)\n")
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'assert CHOSEN_RECIPE == "H", "W 組以 H 方式為基礎"\n'
                'LLM_RUNS.append(("W", "HN", W_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "W", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

# ---- evaluation: 22's final + W ----
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'PRIMARY = f"submission 24e（本次，{ENCODER}＋L＋M＋{V}＋P＋W）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: ENCODER + "LM" + V + "P", PRIMARY: ENCODER + "LM" + V + "PW",
        f"W 取代 {V}（參考）": ENCODER + "LMWP", "W 單獨": "W", f"{V} 單獨": V}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("W", V):')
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
# CFEVER：Submission 24e — OCNLI warm-up 只用 entailment／contradiction（W 組）

與 submission 24 相同，但 warm-up 不用 OCNLI 的 neutral：24 的 Qwen3.5 成員 refutes 判成 NEI 的錯誤反而增加（172 → 204），neutral 可能強化了「相關但不同 → 不足以判斷」。


dev 上漏掉的題目約八成是**標籤錯**，而且多半證據已經完整：模型拿到了正確的句子，卻讀錯了（例如證據完整卻判 NEI、refutes 與 NEI 混淆）。
「讀證據」的核心能力就是自然語言推論（NLI）：句子 A 是否蘊含、矛盾、或無關於句子 B，正好對應 supports／refutes／NEI。
先在大量 NLI 資料上訓練、再在目標任務上訓練（intermediate-task training）是常見的做法；submission 18b 對 encoder 做 OCNLI warm-up 得到 +6 strict，
但從未對現在占多數票的 LLM 成員做過。

**事先固定**：

1. **W 組**：submission 22 選出的訓練方式（H）、N 組的資料、seed 2030（與 H 組相同）。唯一的差別：在平常的 CFEVER 訓練之前，
   LoRA adapter 與三類分類層先在 **OCNLI**（約 5 萬筆原生中文 NLI，轉成繁體）上訓練 1 epoch，用同樣的題目：
   前提當作「證據」、假設當作「敘述」；entailment → A、contradiction → B、neutral → C。
2. **最終預測**：submission 22 的最終預測＋W 組。參考：W 取代 H、W 單獨、H 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
md("## 1. 套件與參數\n\n單張 24 GB GPU；W 組兩個模型依序訓練（各含 OCNLI warm-up），約 3–4 小時。`SUB24_SMOKE=1` 是快速測試。")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋OCNLI")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(OCNLI_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：W 組新訓練（先 OCNLI、再 CFEVER）；L、N、R、H、P 讀取快取")
code(LLM_CELL)
code(M_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 24e

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上一組先在 OCNLI（中文 NLI）上 warm-up、再以同樣方式在 CFEVER 上訓練的 LoRA mini LLM（W 組），證據沿用 submission 20c。

## References

- Hu et al., *OCNLI: Original Chinese Natural Language Inference*, Findings of EMNLP 2020（資料由 github.com/CLUEbenchmark/OCNLI 在程式中下載）。
- Pruksachatkun et al., *Intermediate-Task Transfer Learning with Pretrained Models for Natural Language Understanding*, ACL 2020（先在中間任務上訓練）。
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
