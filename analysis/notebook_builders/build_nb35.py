# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission35.ipynb: W recipe + negation / quantifier and number training data.

29e's remaining REFUTES->NEI errors on dev (analysis/reviews/refutes_to_nei_29e.md): 14% negation / quantifier claims and 13%
numbers / dates, neither targeted before. 35 trains group E = the W recipe (24e: H + OCNLI warm-up, N data, seed 2030,
the same seed as W) on W's data PLUS rule-made examples from train only (analysis/notebook_builders/nb35_aug.py):
  negation inserted into SUPPORTS claims -> REFUTES (half also as NEI with the gold proof removed, so a negation word
  alone does not mean REFUTES); negation removed from SUPPORTS -> REFUTES and from REFUTES -> SUPPORTS; 是->不是 on
  short single-clause REFUTES -> SUPPORTS; year AD<->民國 and Chinese<->Arabic numerals -> SUPPORTS (same meaning);
  changed Chinese counts / 民國 years -> REFUTES.
Only the data differs from W (same recipe and seed), so E vs W is a clean comparison.
Fixed in advance: primary = 29e's rule (28o + swap detector) with E in place of W in 24e (24e''' = a+L+M+H+P+E).
Also reported: 29e itself (reproduced, 2350), E alone vs W alone, and REFUTES->NEI on dev negation / number claims.
Run from the project root:  python analysis/notebook_builders/build_nb35.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission35.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
AUG = (Path(__file__).parent / "nb35_aug.py").read_text(encoding="utf-8")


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
    text = swap(text, 'EXPERIMENT_TAG = "submission-29e"', 'EXPERIMENT_TAG = "submission-35"')
    text = swap(text, 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"',
                'E_PREFIX = "sub35E"   # 本次：W 方式（seed 2030，與 W 相同）＋否定／數字的訓練資料\n'
                'SMOKE = os.environ.get("SUB35_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', '"submission-35-smoke"')
    text = text.replace('"sub27bsmoke', '"sub35smoke')
    text = swap(text, '"sub35smokeX", "sub35smokeY")', '"sub35smokeX", "sub35smokeY")\n    E_PREFIX = "sub35smokeE"')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)

# The augmentation cell goes right after the X / Y data cell.
i = code_with("x_claims, x_contexts, x_targets = ([column[j]")
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (AUG + r'''

aug_c, aug_x, aug_t, aug_counts, aug_examples = build_aug35(train_df, train_ranked)
print("35 的新增訓練資料：", dict(aug_counts), "｜合計", len(aug_c), {labels[k]: v for k, v in sorted(collections.Counter(aug_t).items())})
for kind, rows in aug_examples.items():
    for rule, before, after in rows[:2]:
        print(f"  [{kind}｜{rule}] {before[:50]} → {after[:50]}")
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(aug_c)), min(len(aug_c), TRAIN_LIMIT // 4))
    aug_c, aug_x, aug_t = ([column[j] for j in picked] for column in (aug_c, aug_x, aug_t))
e_claims, e_contexts, e_targets = nei_claims + aug_c, nei_contexts + aug_x, nei_targets + aug_t
print("E 組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())})
''').splitlines(keepends=True)})


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old +
                'LLM_RUNS.append(("E", "HN", E_PREFIX, CLS_SEED, e_claims, e_contexts, e_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（W 方式＋否定／數字資料）\n')
    text = swap(text, '            assert SMOKE, f"{run_group} 組', '            assert SMOKE or run_group == "E", f"{run_group} 組')
    return text


edit("LLM_RUNS = [", runs)


def evaluate(text):
    text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n'
                'SUB24E3, SUB28O3 = f"24e‴（{ENCODER}＋L＋M＋{V}＋P＋E）", "28o‴（24e‴；24e‴ 判 NEI 而 27b 不是時用 27b）"\n'
                'PRIMARY = "submission 35（本次，29e 的規則、24e 的 W 換成 E）"')
    text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n'
                '        SUB24E3: ENCODER + "LM" + V + "PE", SUB28O3: "OVR3", PRIMARY: "SWAPB", "W 單獨": "W", "E 單獨": "E"}')
    text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR3"):
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "P" + ("W" if groups == "OVR" else "E"), split).clone()''')
    text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                'def group_mean_swapb(split, base="OVR3"):\n    p = group_mean(base, split).clone()')
    text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
    text = swap(text, 'for g in ("W", "K", "X", "Y"):', 'for g in ("W", "E"):')
    text = swap(text, "    for name in (SUB24E, SUB27, SUB27B, PRIMARY):",
                '    assert metrics[SUB29E]["strict_hits"] == 2350, "無法重現 29e 的 2350"\n'
                "    for name in (SUB24E, SUB28O, SUB29E, SUB24E3, SUB28O3, PRIMARY):")
    # 本次的目標：dev 上含否定／數字的 claim，refutes→NEI 有沒有減少（診斷用，不影響選擇）。
    text = swap(text, "for name in arms:\n    if name != REF20E:", '''if not SMOKE:
    dev_claims = list(dev_df["claim"])
    subsets = {"否定／數量詞": [bool(_NEG_ANY.search(c)) or any(w in c for w in ("唯一", "之一", "只有", "不只", "僅")) for c in dev_claims],
               "數字／日期": [bool(re.search(r"\\d|民國", c) or _CN_NUM.search(c)) for c in dev_claims]}
    metrics["subsets"] = {}
    for sname, mask in subsets.items():
        mask = torch.tensor(mask)
        row = {}
        for name in ("W 單獨", "E 單獨", SUB24E, SUB24E3, SUB29E, PRIMARY):
            pred = group_mean(arms[name], "dev").argmax(1)
            row[name] = {"n": int(mask.sum()), "accuracy": float((pred[mask] == gold_ids[mask]).float().mean()),
                         "refutes_to_nei": int(((gold_ids == ref_i) & (pred == nei_i) & mask).sum()),
                         "nei_to_refutes": int(((gold_ids == nei_i) & (pred == ref_i) & mask).sum())}
        metrics["subsets"][sname] = row
        print(f"{sname}（dev {int(mask.sum())} 題）：")
        for name, r in row.items():
            print(f"   {name}: accuracy {r['accuracy']:.4f}  refutes→NEI {r['refutes_to_nei']}  NEI→refutes {r['nei_to_refutes']}")
for name in arms:
    if name != REF20E:''')
    return text


edit('PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"', evaluate)

# 29e itself is also checked against its CSV.
i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"' in "".join(c["source"]))
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
if not SMOKE:
    ref29e = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv")
    assert to_labels(group_mean(arms[SUB29E], "test")) == ref29e["predicted_label"].tolist(), "無法重現 submission-29e.csv"
    print("29e 的 test 標籤重現 submission-29e.csv。")
    changed = (submission["predicted_label"] != ref29e["predicted_label"]).to_numpy()
    print("35 與 29e 不同的 test 標籤：真實題", int(changed[~synthetic].sum()), "、樣板題", int(changed[synthetic].sum()))
    print(pd.crosstab(ref29e["predicted_label"][changed], submission["predicted_label"][changed]))
'''.strip("\n").splitlines(keepends=True)})

METHOD = ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 E 組，訓練資料另加只用 train、以規則產生的否定／數量詞與數字資料："
          "supports 插入否定→refutes（一半另做去掉標準證據的 NEI 版本）、去掉否定→相反標籤、西元↔民國與中文↔阿拉伯數字→supports、"
          "改中文數量與民國年→refutes。")
cells[0]["source"] = f"""# CFEVER：Submission 35 — 否定與數字的訓練資料

本次：{METHOD}29e 剩下的 refutes→NEI 錯誤中，否定／數量詞約 14%、數字／日期約 13%，之前都沒有針對過。

**事先固定**：主要結果＝29e 的規則（28o＋逐組替換偵測），24e 中的 W 換成 E（24e‴＝a＋L＋M＋H＋P＋E）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = text.replace(text.split("\n", 1)[0], "# Report — Submission 35", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：{METHOD}主要結果用 29e 的規則；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
