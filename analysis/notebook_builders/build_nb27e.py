# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission27e.ipynb: 27 + the CKIP word/POS diff hint (27d's hint on 27's data).

Same hint as 27d (CKIP segmentation + POS; same-kind content-word swaps listed before the evidence, e.g. 【差異】盜賊↔知縣　),
but on 27's recipe and data: W recipe, N's data with ALL synthetic NEI kept (27d uses 27b's data). So 27e vs 27 isolates the hint.
Groups U (seed 2030) and Z (seed 2034). Final (predeclared): a + L + M + U + Z.
References: 27 (a + L + M + W + K), 24e, U alone, W alone. Upload rule: dynamic (current_best.json + 15).
Code and markdown come from the 27d builder's output with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb27e.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission27e.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb27d.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb27d.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, HINT, LLM, EVAL = 0, 6, 8, 10


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-27d"', 'EXPERIMENT_TAG = "submission-27e"')
src[PARAM] = swap(src[PARAM], 'U_PREFIX, Z_PREFIX = "sub27dU", "sub27dZ"   # U、Z 組（本次）：27b 的方式與資料＋證據前的「差異」提示、seed 2030／2034',
                  'U_PREFIX, Z_PREFIX = "sub27eU", "sub27eZ"   # U、Z 組（本次）：27 的方式與資料（W 方式、N 組資料）＋證據前的「差異」提示、seed 2030／2034')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB27D_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB27E_SMOKE") == "1"')
src[PARAM] = swap(src[PARAM], '        240, "submission-27d-smoke", "sub27dsmokeN", "sub27dsmokeP", "sub27dsmokeW", "sub27dsmokeK", "sub27dsmokeX", "sub27dsmokeY",\n'
                  '        "sub27dsmokeU", "sub27dsmoke")',
                  '        240, "submission-27e-smoke", "sub27esmokeN", "sub27esmokeP", "sub27esmokeW", "sub27esmokeK", "sub27esmokeX", "sub27esmokeY",\n'
                  '        "sub27esmokeU", "sub27esmoke")')

src[HINT] = swap(src[HINT], "u_claims, u_targets = x_claims, x_targets", "u_claims, u_targets = nei_claims, nei_targets   # 27 的資料（保留全部合成 NEI）")
src[HINT] = swap(src[HINT], "u_contexts = [h + x for h, x in zip(build_hints(x_claims, x_contexts), x_contexts)]",
                 "u_contexts = [h + x for h, x in zip(build_hints(nei_claims, nei_contexts), nei_contexts)]")

src[LLM] = swap(src[LLM],
                'LLM_RUNS.append(("X", "HN", X_PREFIX, CLS_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 27b（讀取快取）\n'
                'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 27b（讀取快取）\n',
                '')
src[LLM] = swap(src[LLM], 'os.environ.get("SUB27D_WAIT_FOR")', 'os.environ.get("SUB27E_WAIT_FOR")')

src[EVAL] = swap(src[EVAL], 'SUB27B = f"submission 27b（{ENCODER}＋L＋M＋X＋Y）"\n', '')
src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 27d（本次，{ENCODER}＋L＋M＋U＋Z）"', 'PRIMARY = f"submission 27e（本次，{ENCODER}＋L＋M＋U＋Z）"')
src[EVAL] = swap(src[EVAL], 'SUB27B: ENCODER + "LMXY", PRIMARY: ENCODER + "LMUZ", "U 單獨": "U", "Z 單獨": "Z", "X 單獨": "X", "W 單獨": "W"}',
                 'PRIMARY: ENCODER + "LMUZ", "U 單獨": "U", "Z 單獨": "Z", "W 單獨": "W", "K 單獨": "K"}')
src[EVAL] = swap(src[EVAL], 'for g in ("U", "Z", "X", "Y"):', 'for g in ("U", "Z", "W", "K"):')
src[EVAL] = swap(src[EVAL],
                 '    sub27b_diag = json.loads(find_output("submission-27b-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27b_key = next(k for k in sub27b_diag if k.startswith("submission 27b（本次"))\n'
                 '    assert sub27b_diag[sub27b_key]["strict_hits"] == metrics[SUB27B]["strict_hits"], "無法重現 submission 27b 的結果"\n'
                 '    for name in (SUB27, SUB27B, PRIMARY, "U 單獨", "X 單獨"):',
                 '    for name in (SUB27, PRIMARY, "U 單獨", "W 單獨"):')
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 27e — 27＋證據前的「差異」提示（U、Z 組）

與 27d 相同的差異提示（CKIP 斷詞與詞性標記；claim 與證據子句以詞對齊，前後有相同詞夾住、兩邊同類實詞的短替換列在證據前，
例如 `【差異】盜賊↔知縣　`），但建立在 submission 27 的方式與資料上（W 方式、N 組資料、保留全部合成 NEI）。
所以 27e 與 27 的差別只有提示。

**事先固定**：U、Z 組＝W 方式＋N 組資料＋差異提示（訓練與推論都加）、seed 2030／2034。最終預測＝a＋L＋M＋U＋Z。
參考：27、24e、U 單獨、W 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\nU、Z 組各兩個模型（各含 OCNLI warm-up），單張 GPU 依序約 6.5 小時。`SUB27E_SMOKE=1` 是快速測試。")
llm_md = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 5."))
set_md(llm_md, "## 5. Mini LLM 分類器：U、Z 組新訓練；其餘讀取快取")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = swap(text, "# Report — Submission 27d", "# Report — Submission 27e")
text = swap(text, "、且訓練資料不含由 refutes claim 產生之合成 NEI 的 LoRA mini LLM", " 的 LoRA mini LLM")
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
