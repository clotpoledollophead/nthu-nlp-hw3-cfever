# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission34.ipynb: 29e with more training seeds (seed-averaged groups).

29e = 28o (24e = a+L+M+H+P+W; where 24e says NEI and 27b = a+L+M+X+Y does not -> 27b) + the per-pair swap detector.
Several groups are the same recipe with different seeds: W (seed 2030) and K (2034) are the W recipe; X (2030), Y (2034) and
33's U (2031), V (2035) are the X recipe. 34 trains two more W-recipe seeds, S (2031) and T (2035), and replaces each group by
its SEED AVERAGE (member-wise mean, so the group weights in the ensemble stay as in 24e / 27b):
  w = mean(W, K, S, T)      x = mean(X, U)      y = mean(Y, V)
Fixed in advance: primary = 29e's swap detector on 28o's rule with 24e' = a+L+M+H+P+w and 27b' = a+L+M+x+y.
Also reported: 24e', 27b', 28o' and 29e itself (reproduced). U / V come from 33 (GPU 1): the notebook waits for their caches.
Run from the project root:  python analysis/notebook_builders/build_nb34.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission34.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29e.py", "--force", "--out", str(path)], check=True,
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
    text = swap(text, 'EXPERIMENT_TAG = "submission-29e"', 'EXPERIMENT_TAG = "submission-34"')
    text = swap(text, 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"',
                'S_PREFIX, T_PREFIX, S_SEED, T_SEED = "sub34S", "sub34T", 2031, 2035   # 本次：W 方式換 seed\n'
                'U_PREFIX, V_PREFIX, U_SEED, V_SEED = "sub33U", "sub33V", 2031, 2035   # submission 33：X 方式換 seed（讀取快取）\n'
                'SMOKE = os.environ.get("SUB34_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', '"submission-34-smoke"')
    text = text.replace('"sub27bsmoke', '"sub34smoke')
    text = swap(text, '"sub34smokeX", "sub34smokeY")',
                '"sub34smokeX", "sub34smokeY")\n    S_PREFIX, T_PREFIX, U_PREFIX, V_PREFIX = "sub34smokeS", "sub34smokeT", "sub34smokeU", "sub34smokeV"')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old +
                'LLM_RUNS.append(("S", "HN", S_PREFIX, S_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（W 方式）\n'
                'LLM_RUNS.append(("T", "HN", T_PREFIX, T_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（W 方式）\n'
                'LLM_RUNS.append(("U", "HN", U_PREFIX, U_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 33\n'
                'LLM_RUNS.append(("V", "HN", V_PREFIX, V_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 33\n')
    text = swap(text, '            assert SMOKE, f"{run_group} 組', '            assert SMOKE or run_group in ("S", "T"), f"{run_group} 組')
    text = swap(text, '        if cache_path.exists():\n            llm_probs[model_name] = torch.load(',
                '        if run_group in ("U", "V") and not SMOKE and not cache_path.exists():   # 由 submission 33（GPU 1）訓練：等它的快取\n'
                '            print(f"等待 submission 33 的快取：{cache_path.name}", flush=True)\n'
                '            while not cache_path.exists():\n'
                '                time.sleep(60)\n'
                '            time.sleep(30)\n'
                '        if cache_path.exists():\n            llm_probs[model_name] = torch.load(')
    return text


edit("LLM_RUNS = [", runs)

SEED_AVG = r'''
# 本次：同一方式、不同 seed 的組，逐模型取平均（組的權重與 24e／27b 相同）。
def seed_average(*groups):
    return {m: {sp: torch.stack([group_probs[g][m][sp].float() for g in groups]).mean(0) for sp in ("dev", "test")}
            for m in group_probs[groups[0]]}
group_probs["w"] = seed_average("W", "K", "S", "T")
group_probs["x"] = seed_average("X", "U")
group_probs["y"] = seed_average("Y", "V")
'''


def evaluate(text):
    first = "def group_mean(groups, split):\n    return torch.stack"
    text = swap(text, first, SEED_AVG.strip("\n") + "\n" + first)
    text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n'
                'SUB24E2, SUB27B2, SUB28O2 = f"24e′（{ENCODER}＋L＋M＋{V}＋P＋w）", f"27b′（{ENCODER}＋L＋M＋x＋y）", "28o′（24e′；24e′ 判 NEI 而 27b′ 不是時用 27b′）"\n'
                'PRIMARY = "submission 34（本次，29e 的規則用 seed 平均的組）"')
    text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n'
                '        SUB24E2: ENCODER + "LM" + V + "Pw", SUB27B2: ENCODER + "LMxy", SUB28O2: "OVR2", PRIMARY: "SWAPB"}')
    text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(ENCODER + "LMXY", split)''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR2"):
        return _plain_group_mean(groups, split)
    w, xy = ("W", "XY") if groups == "OVR" else ("w", "xy")
    p24 = _plain_group_mean(ENCODER + "LM" + V + "P" + w, split).clone()
    p27b = _plain_group_mean(ENCODER + "LM" + xy, split)''')
    text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                'def group_mean_swapb(split, base="OVR2"):\n    p = group_mean(base, split).clone()')
    text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
    text = swap(text, "    for name in (SUB24E, SUB27, SUB27B, PRIMARY):",
                '    assert metrics[SUB29E]["strict_hits"] == 2350, "無法重現 29e 的 2350"\n'
                "    for name in (SUB24E, SUB27B, SUB28O, SUB29E, SUB24E2, SUB27B2, SUB28O2, PRIMARY):")
    return text


edit('PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"', evaluate)

# 29e itself is also written for comparison (labels must equal submission-29e.csv).
i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"' in "".join(c["source"]))
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
if not SMOKE:
    ref29e = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv")
    assert to_labels(group_mean(arms[SUB29E], "test")) == ref29e["predicted_label"].tolist(), "無法重現 submission-29e.csv"
    print("29e 的 test 標籤重現 submission-29e.csv。")
    sub28o = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv")
    print("34 與 29e 不同的 test 標籤：", int((submission["predicted_label"] != ref29e["predicted_label"]).sum()),
          "｜與 28o 不同：", int((submission["predicted_label"] != sub28o["predicted_label"]).sum()))
'''.strip("\n").splitlines(keepends=True)})

METHOD = ("29e 的規則（28o＋逐組替換偵測），但同一方式、不同 seed 的組取平均：W 方式再訓練 seed 2031、2035 兩組（S、T），"
          "w＝W、K、S、T 的平均；x＝X 與 33 的 U 平均；y＝Y 與 33 的 V 平均。")
cells[0]["source"] = f"""# CFEVER：Submission 34 — 29e 加更多 seed

本次：{METHOD}組的權重與 24e／27b 相同，只降低 seed 造成的變異。

**事先固定**：主要結果＝29e 的替換偵測，套用在 24e′＝a＋L＋M＋H＋P＋w、27b′＝a＋L＋M＋x＋y 的 28o 規則上。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = text.replace(text.split("\n", 1)[0], "# Report — Submission 34", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：{METHOD}證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
