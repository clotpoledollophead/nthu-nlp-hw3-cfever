# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28i.ipynb: 28b with RERANKER backbones for the REFUTES-vs-NEI specialist.

Same as 28b (data, epochs, gate, 0.5 mix; base = 24e), but the two specialist models are rerankers, pretrained to judge
whether a passage is really about a query: Qwen/Qwen3-Reranker-0.6B and BAAI/bge-reranker-v2-m3 (568M). REFUTES evidence is
about the claim's exact subject with one detail changed; NEI evidence is often only loosely related, a signal NLI and the
3-way classifiers do not model directly. Both are fine-tuned as 2-class classifiers (new head), lr 1e-5, gradient checkpointing.
Run from the project root:  python analysis/notebook_builders/build_nb28i.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28i.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


param = code_with('EXPERIMENT_TAG = "submission-28b"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28b"', 'EXPERIMENT_TAG = "submission-28i"')
text = swap(text, 'SPEC_PREFIX = "sub28bS"            # refutes／NEI 專家（本次）\n'
                  'SPEC_MODELS = [("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5), ("hfl/chinese-roberta-wwm-ext-large", 2e-5)]',
            'SPEC_PREFIX = "sub28iS"            # refutes／NEI 專家（本次，reranker）\n'
            'SPEC_MODELS = [("Qwen/Qwen3-Reranker-0.6B", 1e-5), ("BAAI/bge-reranker-v2-m3", 1e-5)]')
text = swap(text, 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28I_SMOKE") == "1"')
text = swap(text, '"submission-28b-smoke"', '"submission-28i-smoke"')
text = swap(text, 'SPEC_PREFIX = "sub28bsmokeS"', 'SPEC_PREFIX = "sub28ismokeS"')
cells[param]["source"] = text.splitlines(keepends=True)

spec = code_with("refutes／NEI 專家：只回答")
text = "".join(cells[spec]["source"])
text = swap(text, "    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS\n",
            "    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS\n"
            "    if tok.pad_token is None:\n"
            "        tok.pad_token = tok.eos_token\n"
            "    model.config.pad_token_id = tok.pad_token_id   # Qwen3 的分類頭以最後一個非 padding token 判斷\n"
            "    model.gradient_checkpointing_enable()\n")
text = swap(text, "    model.eval()\n    out = {}", "    model.gradient_checkpointing_disable()\n    model.eval()\n    out = {}")
cells[spec]["source"] = text.splitlines(keepends=True)

ev = code_with('PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', 'PRIMARY = f"submission 28i（本次，24e＋reranker 的 refutes／NEI 專家）"')
text = text.replace("未通過（28b＝24e）", "未通過（28i＝24e）")
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28i — 以 reranker 為底的 refutes／NEI 專家

與 28b 相同（資料、epochs、gate、0.5 混合；base＝24e），只把專家的兩個模型換成 **reranker**：`Qwen/Qwen3-Reranker-0.6B` 與
`BAAI/bge-reranker-v2-m3`（568M）。reranker 預訓練的任務是判斷「這段文字是否真的在講這個查詢」：refutes 的證據講的正是 claim 的同一件事、
只改了一個細節；NEI 的證據常常只是相關。這是 NLI 與三類分類器沒有直接學到的訊號。兩者都換上新的二分類頭微調（lr 1e-5）。

**事先固定**：gate 與混合同 28b（AUC 必須高於 24e，通過才以 0.5 比例重新分配 refutes／NEI；否則 28i＝24e）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n兩個 reranker 專家依序訓練（各約 40–60 分鐘）；其餘全部讀取快取。`SUB28I_SMOKE=1` 是快速測試。")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28b", "# Report — Submission 28i", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合；另以 Qwen3-Reranker-0.6B 與 bge-reranker-v2-m3 訓練只分 refutes／NEI 的專家，"
                       "在 24e 前兩名為 refutes／NEI 的題目上，以事先固定的 gate 與 0.5 比例重新分配這兩類的機率；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
