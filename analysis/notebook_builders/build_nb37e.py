# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission37e.ipynb (and 37f): one new group in place of W in 29e's rule.

Both use the W recipe and seed (24e: H + OCNLI warm-up, N data, seed 2030), so the new group vs W is a clean comparison.
  37e (group T, self-training): W's data PLUS 29e's confident REAL test predictions as pseudo-labels: real test claims
      (id < 32000) where 28o's averaged probability (the probabilities behind 29e) is >= 0.9 and agrees with
      submission-29e.csv's label (about 1,570 claims; on dev, 28o's predictions at >= 0.9 are 91.9% right), each with its
      own 20c evidence as context. Dev stays unseen, so dev strict is still a valid check.
  37f (group G, wider evidence): the model reads 8 evidence sentences instead of 5. Training data = W's data rebuilt with
      EVIDENCE_TOP_K = 8 (same builder, same rng); dev / test contexts = 20c's 5 sentences + the next 3 of the first-pass
      encoder ranking (sub14 scores) that are not already among them.
Fixed in advance: primary = 29e's rule (28o + swap detector) with the new group in place of W in 24e. Bar: current_best + 15.
Run from the project root:  python analysis/notebook_builders/build_nb37e.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = globals().get("VARIANT", "e")         # "e" = 37e (self-training), "f" = 37f (8 evidence sentences)
TAG, G = "37" + VARIANT, {"e": "T", "f": "G"}[VARIANT]
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{TAG}.ipynb")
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
    text = swap(text, 'EXPERIMENT_TAG = "submission-29e"', f'EXPERIMENT_TAG = "submission-{TAG}"')
    text = swap(text, 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"',
                f'E_PREFIX = "sub{TAG}{G}"   # 本次：W 方式（seed 2030，與 W 相同）的新組\n'
                f'SMOKE = os.environ.get("SUB{TAG.upper()}_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', f'"submission-{TAG}-smoke"')
    text = text.replace('"sub27bsmoke', f'"sub{TAG}smoke')
    text = swap(text, f'"sub{TAG}smokeX", "sub{TAG}smokeY")', f'"sub{TAG}smokeX", "sub{TAG}smokeY")\n    E_PREFIX = "sub{TAG}smoke{G}"')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)

# The augmentation cell goes right after the X / Y data cell.
i = code_with("x_claims, x_contexts, x_targets = ([column[j]")
DATA_E = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 37e：self-training。29e 有把握的真實 test 題（28o 的平均機率 ≥ 0.9，且與 submission-29e.csv 的標籤相同）當作虛擬標籤加入訓練資料。
PSEUDO_MIN_PROB = 0.9
_ens_groups = {"a": "sub20fA", "L": "sub20llm", "M": "sub20dx20c", "H": "sub21c", "P": "sub22", "W": "sub24e", "X": "sub27bX", "Y": "sub27bY"}
def _load_group(prefix):
    files = sorted(f for f in glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_*.pt")) if "smoke" not in f)
    assert files, prefix
    return [torch.load(f, map_location="cpu", weights_only=True)["test"].float() for f in files]
_ens = {g: _load_group(p) for g, p in _ens_groups.items()}
_flat = lambda gs: torch.stack([x for g in gs for x in _ens[g]]).mean(0)
p28o_test = _flat("aLMHPW").clone()
_p27b = _flat("aLMXY")
_rows = (p28o_test.argmax(1) == label_to_id["NOT ENOUGH INFO"]) & (_p27b.argmax(1) != label_to_id["NOT ENOUGH INFO"])
p28o_test[_rows] = _p27b[_rows]
_sub29e = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv")
assert _sub29e["id"].tolist() == test_df["id"].tolist()
pseudo = [n for n in range(len(test_df)) if test_df["id"].iloc[n] < 32000 and p28o_test[n].max() >= PSEUDO_MIN_PROB
          and labels[int(p28o_test[n].argmax())] == _sub29e["predicted_label"].iloc[n]]
aug_c = [test_df["claim"].iloc[n] for n in pseudo]
aug_x = [test_contexts_20c[n] for n in pseudo]
aug_t = [label_to_id[_sub29e["predicted_label"].iloc[n].upper()] for n in pseudo]
print(f"37e 虛擬標籤：真實 test 題 {len(pseudo)} 題（28o 機率 ≥ {PSEUDO_MIN_PROB}、與 29e 標籤相同）",
      {labels[k]: v for k, v in sorted(collections.Counter(aug_t).items())})
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(aug_c)), min(len(aug_c), TRAIN_LIMIT // 4))
    aug_c, aug_x, aug_t = ([column[j] for j in picked] for column in (aug_c, aug_x, aug_t))
e_claims, e_contexts, e_targets = nei_claims + aug_c, nei_contexts + aug_x, nei_targets + aug_t
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())})
"""
DATA_F = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 37f：模型讀 8 句證據。訓練資料用同一個 build_training（同樣的 rng）、EVIDENCE_TOP_K 暫時設為 8；
# dev／test 用 20c 的 5 句＋第一輪 encoder 排序（sub14 的分數）中接下來不重複的 3 句。
WIDE_K = 8
EVIDENCE_TOP_K = WIDE_K
print("8 句證據的 N 組資料：")
e_claims, e_contexts, e_targets = build_training(train_df, train_ranked, verbose=True, partial_nei=True)
EVIDENCE_TOP_K = 5
assert e_claims == full_claims and e_targets == full_targets, "8 句版本的資料應與 N 組逐筆對應（只有證據不同）"
_test_scored = {name: load_scores(f"rerank_scores_sub14_{name}_test_*.json") for name in ("roberta", "deberta")}
test_ranked = [averaged(a, b) for a, b in zip(_test_scored["roberta"], _test_scored["deberta"])]
assert len(test_ranked) == len(test_df)
def widen(evidence, ranked):
    out = [list(e) for e in evidence[:5]]
    for e in ranked:
        if len(out) >= WIDE_K:
            break
        if list(e) not in out and e[1] in page_sentences.get(e[0], {}):
            out.append(list(e))
    return out
_extra = {e[0] for r in test_ranked for e in r[:20]} - set(page_sentences)
if _extra:   # 測試集排序中、尚未載入的頁面
    with Path("wiki_pages.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            page = json.loads(line)
            if page["id"] in _extra:
                page_sentences[page["id"]] = {int(p[0]): p[1].strip() for p in (r.split("\t") for r in page["lines"].split("\n"))
                                              if len(p) >= 2 and p[0].isdigit() and p[1].strip()}
dev_evidence_8 = [widen(e, r) for e, r in zip(dev_evidence_20c, dev_ranked)]
test_evidence_8 = [widen(e, r) for e, r in zip(test_evidence_20c, test_ranked)]
dev_contexts_8 = [build_context(e) for e in dev_evidence_8]
test_contexts_8 = [build_context(e) for e in test_evidence_8]
inference_fingerprint_8 = fingerprint("8 句證據", list(dev_df["claim"]), dev_contexts_8, list(test_df["claim"]), test_contexts_8)
E_INPUTS = [("dev", dev_df, dev_contexts_8), ("test", test_df, test_contexts_8)]
dev_gold_new = sum(1 for row, e5, e8 in zip(dev_df.itertuples(), dev_evidence_20c, dev_evidence_8) if row.label.upper() != "NOT ENOUGH INFO"
                   and not any({(i[2], i[3]) for i in g} <= set(map(tuple, e5[:5])) for g in row.evidence)
                   and any({(i[2], i[3]) for i in g} <= set(map(tuple, e8)) for g in row.evidence))
print("dev：前 5 句沒有完整標準證據、8 句時有的 claim：", dev_gold_new)
print("證據平均句數：dev", sum(map(len, dev_evidence_8)) / len(dev_evidence_8), "、test", sum(map(len, test_evidence_8)) / len(test_evidence_8))
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(e_claims)), TRAIN_LIMIT)
    e_claims, e_contexts, e_targets = ([column[j] for j in picked] for column in (e_claims, e_contexts, e_targets))
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())})
"""
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": ({"e": DATA_E, "f": DATA_F}[VARIANT]).strip("\n").splitlines(keepends=True)})


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old +
                (f'LLM_RUNS.append(("{G}", "HN", E_PREFIX, CLS_SEED, e_claims, e_contexts, e_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（W 方式＋虛擬標籤）\n'
                 if VARIANT == "e" else
                 f'LLM_RUNS.append(("{G}", "HN", E_PREFIX, CLS_SEED, e_claims, e_contexts, e_targets, inference_fingerprint_8, E_INPUTS))   # 本次（W 方式、8 句證據）\n'))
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

METHOD = {"e": ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 T 組，訓練資料另加 29e 有把握的真實 test 題當作虛擬標籤"
                 "（28o 的平均機率 ≥ 0.9 且與 29e 的標籤相同，約 1,570 題；dev 上這個信心水準的正確率 91.9%）。dev 沒有用到，仍可評估。"),
          "f": ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 G 組，模型讀 8 句證據而不是 5 句：訓練資料以 8 句重建；"
                "dev／test 用 20c 的 5 句＋第一輪 encoder 排序中接下來的 3 句。")}[VARIANT]
TITLE = {"e": "self-training（test 虛擬標籤）", "f": "8 句證據"}[VARIANT]
WHY = {"e": "dev 與真實 test 題來自同一個母體；用有把握的 test 預測增加訓練資料，而 dev 仍可當作檢查。",
       "f": "29e 的 refutes→NEI 錯誤中約 18% 是證據沒找齊；讀更多句子可能看到排在第 6–8 名的反駁句。"}[VARIANT]
cells[0]["source"] = f"""# CFEVER：Submission {TAG} — {TITLE}

本次：{METHOD}{WHY}

**事先固定**：主要結果＝29e 的規則（28o＋逐組替換偵測），24e 中的 W 換成 {G}。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""".splitlines(keepends=True)
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = text.replace(text.split("\n", 1)[0], f"# Report — Submission {TAG}", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + f"**方法**：{METHOD}主要結果用 29e 的規則；證據沿用 submission 20c。" + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
