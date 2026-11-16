# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission37.ipynb (and 37b): W recipe + contrastive evidence (VitaminC-style).

36 showed the voters cannot tell "the evidence contradicts this" from "the evidence does not cover this". 37 trains one new
group = the W recipe (24e: H + OCNLI warm-up, N data, seed 2030, the same seed as W) on W's data PLUS contrast sets built
from train only (analysis/notebook_builders/nb37_aug.py), using the cached word-level diff hints of the training data:
  1. a REFUTES claim whose evidence differs by one swapped word (claim a, evidence b): evidence rewritten b->a -> SUPPORTS;
  2. the same claim with the evidence clause that contains b deleted -> NOT ENOUGH INFO (37 only, not 37b);
  3. a SUPPORTS claim: a word shared by claim and evidence replaced IN THE EVIDENCE by a word annotators swapped it for
     elsewhere in train -> REFUTES.
Each new example shares its claim with an original example and differs from it in one evidence word or clause.
37 = legs 1+2+3 (group Z); 37b = legs 1+3 (group Q), to separate the effect of the NEI leg.
Fixed in advance: primary = 29e's rule (28o + swap detector) with the new group in place of W in 24e.
Run from the project root:  python analysis/notebook_builders/build_nb37.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = globals().get("VARIANT", "")          # "" = 37 (with the NEI leg), "b" = 37b (without)
TAG, G, WITH_NEI = "37" + VARIANT, ("Q" if VARIANT else "Z"), not VARIANT
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{TAG}.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb29e.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb29e.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
AUG = (Path(__file__).parent / "nb37_aug.py").read_text(encoding="utf-8")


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
    text = swap(text, 'EXPERIMENT_TAG = "submission-29e"', f'EXPERIMENT_TAG = "submission-{TAG}"')
    text = swap(text, 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"',
                f'E_PREFIX = "sub{TAG}{G}"   # 本次：W 方式（seed 2030，與 W 相同）＋對比式證據\n'
                f'SMOKE = os.environ.get("SUB{TAG.upper()}_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', f'"submission-{TAG}-smoke"')
    text = text.replace('"sub27bsmoke', f'"sub{TAG}smoke')
    text = swap(text, f'"sub{TAG}smokeX", "sub{TAG}smokeY")', f'"sub{TAG}smokeX", "sub{TAG}smokeY")\n    E_PREFIX = "sub{TAG}smoke{G}"')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)

# The augmentation cell goes right after the X / Y data cell.
i = code_with("x_claims, x_contexts, x_targets = ([column[j]")
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (AUG + r'''

# 訓練資料的差異提示（28 系列已算好的快取；key 由完整的 N 組資料決定，smoke 與正式執行相同）。
_hint_path = OUTPUT_DIR / "cache/diff_hints" / f"hints_{fingerprint('diff hints v1', list(full_claims), list(full_contexts))}.json"
assert _hint_path.exists(), f"找不到訓練資料的差異提示快取：{_hint_path.name}"
train_hints = json.loads(_hint_path.read_text(encoding="utf-8"))
assert len(train_hints) == len(full_claims)
WITH_NEI_LEG = __WITH_NEI__
aug_c, aug_x, aug_t, aug_counts, aug_examples = build_aug37(full_claims, full_contexts, full_targets, n_original, train_hints, WITH_NEI_LEG)
print("37 的新增訓練資料：", dict(aug_counts), "｜合計", len(aug_c), {labels[k]: v for k, v in sorted(collections.Counter(aug_t).items())})
for kind, rows in aug_examples.items():
    for claim, change in rows[:3]:
        print(f"  [{kind}] {claim[:50]} ｜ {change}")
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(aug_c)), min(len(aug_c), TRAIN_LIMIT // 4))
    aug_c, aug_x, aug_t = ([column[j] for j in picked] for column in (aug_c, aug_x, aug_t))
e_claims, e_contexts, e_targets = nei_claims + aug_c, nei_contexts + aug_x, nei_targets + aug_t
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())})
'''.replace("__WITH_NEI__", str(WITH_NEI))).splitlines(keepends=True)})


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old +
                f'LLM_RUNS.append(("{G}", "HN", E_PREFIX, CLS_SEED, e_claims, e_contexts, e_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（W 方式＋對比式證據）\n')
    text = swap(text, '            assert SMOKE, f"{run_group} 組', f'            assert SMOKE or run_group == "{G}", ' + 'f"{run_group} 組')
    return text


edit("LLM_RUNS = [", runs)


def evaluate(text):
    text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n'
                'SUB24E3, SUB28O3 = f"24e‴（{ENCODER}＋L＋M＋{V}＋P＋__G__）", "28o‴（24e‴；24e‴ 判 NEI 而 27b 不是時用 27b）"\n'.replace("__G__", G) +
                f'PRIMARY = "submission {TAG}（本次，29e 的規則、24e 的 W 換成 {G}）"')
    text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n'
                f'        SUB24E3: ENCODER + "LM" + V + "P{G}", SUB28O3: "OVR3", PRIMARY: "SWAPB", "W 單獨": "W", "{G} 單獨": "{G}"' + '}')
    text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR3"):
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "P" + ("W" if groups == "OVR" else "__G__"), split).clone()'''.replace("__G__", G))
    text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                'def group_mean_swapb(split, base="OVR3"):\n    p = group_mean(base, split).clone()')
    text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
    text = swap(text, 'for g in ("W", "K", "X", "Y"):', f'for g in ("W", "{G}"):')
    text = swap(text, "    for name in (SUB24E, SUB27, SUB27B, PRIMARY):",
                '    assert metrics[SUB29E]["strict_hits"] == 2350, "無法重現 29e 的 2350"\n'
                "    for name in (SUB24E, SUB28O, SUB29E, SUB24E3, SUB28O3, PRIMARY):")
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
    print("本次與 29e 不同的 test 標籤：真實題", int(changed[~synthetic].sum()), "、樣板題", int(changed[synthetic].sum()))
    print(pd.crosstab(ref29e["predicted_label"][changed], submission["predicted_label"][changed]))
'''.strip("\n").splitlines(keepends=True)})

METHOD = ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的新組，訓練資料另加只用 train 產生的對比式證據（VitaminC 的作法）："
          "refutes claim 的證據改成 claim 的說法→supports" + ("、刪掉證據中相關的子句→NEI" if WITH_NEI else "") +
          "、supports claim 的證據換掉一個詞→refutes。每筆新資料與一筆原始資料只差證據裡的一個詞或子句。")
cells[0]["source"] = f"""# CFEVER：Submission {TAG} — 對比式證據

本次：{METHOD}36 顯示模型分不出「證據反駁」與「證據沒有談到」；對比式資料讓標籤只取決於證據裡的那個詞。

**事先固定**：主要結果＝29e 的規則（28o＋逐組替換偵測），24e 中的 W 換成 {G}。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = text.replace(text.split("\n", 1)[0], f"# Report — Submission {TAG}", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：{METHOD}主要結果用 29e 的規則；證據沿用 submission 20c。參考：Schuster et al., *Get Your Vitamin C! Robust Fact Verification with Contrastive Evidence*, NAACL 2021。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
