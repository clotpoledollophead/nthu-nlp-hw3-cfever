# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission33.ipynb: more training seeds for 27b's X / Y groups.

27b = a + L + M + X + Y (X: seed 2030, Y: seed 2034). 33 trains two more groups with exactly the same recipe and data,
only the seed changes: U (X's recipe, seed 2031) and V (Y's recipe, seed 2035). Averaging more seeds reduces variance.
Fixed in advance: primary = a + L + M + X + Y + U + V. Also reported: the 28o rule with 33 in place of 27b
(24e, except where 24e says NEI and 33 does not -> 33), written to submission-33o.csv.
Run from the project root:  python analysis/notebook_builders/build_nb33.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission33.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "base.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb27b.py", "--force", "--out", str(path)], check=True,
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


def edit(marker, fn):
    i = code_with(marker)
    cells[i]["source"] = fn("".join(cells[i]["source"])).splitlines(keepends=True)


def params(text):
    text = swap(text, 'EXPERIMENT_TAG = "submission-27b"', 'EXPERIMENT_TAG = "submission-33"')
    text = swap(text, 'SMOKE = os.environ.get("SUB27B_SMOKE") == "1"',
                'U_PREFIX, V_PREFIX, U_SEED, V_SEED = "sub33U", "sub33V", 2031, 2035   # 本次：X、Y 方式換 seed\n'
                'SMOKE = os.environ.get("SUB33_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', '"submission-33-smoke"')
    text = text.replace('"sub27bsmoke', '"sub33smoke')
    text = swap(text, '"sub33smokeX", "sub33smokeY")', '"sub33smokeX", "sub33smokeY")\n    U_PREFIX, V_PREFIX = "sub33smokeU", "sub33smokeV"')
    return text


edit('EXPERIMENT_TAG = "submission-27b"', params)


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old.replace("   # 本次", "   # submission 27b（讀取快取）") +
                'LLM_RUNS.append(("U", "HN", U_PREFIX, U_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
                'LLM_RUNS.append(("V", "HN", V_PREFIX, V_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n')
    text = text.replace('LLM_RUNS.append(("X", "HN", X_PREFIX, CLS_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次',
                        'LLM_RUNS.append(("X", "HN", X_PREFIX, CLS_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 27b（讀取快取）')
    text = swap(text, 'assert SMOKE or run_group in ("X", "Y")', 'assert SMOKE or run_group in ("U", "V")')
    return text


edit("LLM_RUNS = [", runs)


def evaluate(text):
    text = swap(text, 'for g in ("X", "Y", "W", "K"):', 'for g in ("X", "Y", "U", "V"):')
    text = swap(text, 'PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"',
                'SUB27B = f"submission 27b（{ENCODER}＋L＋M＋X＋Y）"\nPRIMARY = f"submission 33（本次，{ENCODER}＋L＋M＋X＋Y＋U＋V）"')
    text = swap(text, 'PRIMARY: ENCODER + "LMXY", "X 單獨": "X", "Y 單獨": "Y", "W 單獨": "W", "K 單獨": "K"}',
                'SUB27B: ENCODER + "LMXY", PRIMARY: ENCODER + "LMXYUV", "X 單獨": "X", "Y 單獨": "Y", "U 單獨": "U", "V 單獨": "V",\n'
                '        "X＋U（seed 平均）": "XU", "Y＋V（seed 平均）": "YV"}')
    text = swap(text, 'for name in (SUB27, PRIMARY, "X 單獨", "W 單獨"):', 'for name in (SUB24E, SUB27B, PRIMARY, "X 單獨", "U 單獨"):')
    return text


edit('PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"', evaluate)

RULE_O = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 28o 的規則換成 33：24e 判 NEI 而 33 不是時用 33（事先固定；另存 submission-33o.csv）。28o 本身（24e＋27b）必須重現 2348。
def rule_o(base_groups, other_groups, split):
    p, q = group_mean(base_groups, split), group_mean(other_groups, split)
    rows = (p.argmax(1) == label_to_id["NOT ENOUGH INFO"]) & (q.argmax(1) != label_to_id["NOT ENOUGH INFO"])
    p[rows] = q[rows]
    return p
nei_i, ref_i = label_to_id["NOT ENOUGH INFO"], label_to_id["REFUTES"]
for name, other in (("28o（24e，否則 27b）", arms[SUB27B]), ("33o（24e，否則 33）", arms[PRIMARY])):
    p = rule_o(arms[SUB24E], other, "dev")
    hit, metrics[name] = summary(p)
    pred = p.argmax(1)
    metrics[name]["refutes_to_nei"] = int(((gold_ids == ref_i) & (pred == nei_i)).sum())
    print(f"{name}: CFEVER {metrics[name]['cfever']:.4f} ({metrics[name]['strict_hits']}/3000)  refutes→NEI {metrics[name]['refutes_to_nei']}")
if not SMOKE:
    assert metrics["28o（24e，否則 27b）"]["strict_hits"] == 2348, "無法重現 28o 的 2348"
    o_labels = to_labels(rule_o(arms[SUB24E], arms[PRIMARY], "test"))
    pd.DataFrame({"id": test_df["id"], "predicted_label": o_labels,
                  "predicted_evidence": [json.dumps([] if l == "NOT ENOUGH INFO" else e, ensure_ascii=False)
                                         for l, e in zip(o_labels, test_evidence_20c)]}).to_csv(OUTPUT_DIR / "submission-33o.csv", index=False, encoding="utf-8")
    sub28o = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv")
    print("寫出 submission-33o.csv ｜與 28o 不同的 test 標籤：", int((sub28o["predicted_label"] != pd.Series(o_labels)).sum()))
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
'''
i = code_with('output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"')
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": RULE_O.strip("\n").splitlines(keepends=True)})

METHOD = "27b（a＋L＋M＋X＋Y）再加兩組相同方式、相同資料、只換 seed 的 LoRA mini LLM（U：X 的方式 seed 2031；V：Y 的方式 seed 2035）。"
cells[0]["source"] = f"""# CFEVER：Submission 33 — X、Y 組多訓練兩個 seed

本次：{METHOD}多個 seed 平均可以降低變異。

**事先固定**：主要結果＝a＋L＋M＋X＋Y＋U＋V；另外報告 28o 的規則換成 33（24e 判 NEI 而 33 不是時用 33，另存 submission-33o.csv）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 27b", "# Report — Submission 33", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：{METHOD}證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
