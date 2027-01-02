# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission37c.ipynb: 29e with its LLM groups retrained on train + dev.

Every model so far was trained on train only; dev (3,000 claims from the same pool as the real test claims) was used only
for measuring. 37c retrains five of 29e's LLM groups with the SAME recipes, seeds and data builders, on train + dev:
  h (H recipe, seed 2030), p (H, 2034), w (W recipe = H + OCNLI warm-up, 2030)      -> 24e″ = a+L+M+h+p+w
  x (W recipe, 2030), y (W recipe, 2034), REFUTES-derived synthetic NEI dropped   -> 27b″ = a+L+M+x+y
The encoders (a), L and M stay as they are (trained on train only). Primary = 29e's rule (28o's override + swap detector)
on 24e″ / 27b″.
DEV SCORES OF THE NEW GROUPS ARE NOT VALID (dev is training data): the notebook prints them marked as such, never updates
current_best.json, and the upload rule is switched off. The only check is the public leaderboard. 29e itself is rebuilt
from the caches and must reproduce 2350 / submission-29e.csv.
Two GPUs: `--part B` writes a notebook that stops after the training cell and trains only x and y (run with
SUB37C_PART=B on the other GPU, see analysis/queues/run_37c_partB.sh); the main notebook trains h, p, w and waits for x / y.
Run from the project root:  python analysis/notebook_builders/build_nb37c.py [--force] [--out PATH] [--part B]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else ""
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission37c.ipynb")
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
    text = swap(text, 'EXPERIMENT_TAG = "submission-29e"', 'EXPERIMENT_TAG = "submission-37c"')
    text = swap(text, 'SMOKE = os.environ.get("SUB29E_SMOKE") == "1"',
                'TD_PREFIX = {g: "sub37c" + g for g in "hpwxy"}   # 本次：用 train＋dev 重新訓練的組\n'
                'PART = os.environ.get("SUB37C_PART", "")          # "B"：另一張 GPU，只訓練 x、y\n'
                'PART_B_FAILED = Path("analysis/.37c_partB_failed")\n'
                'SMOKE = os.environ.get("SUB37C_SMOKE") == "1"')
    text = swap(text, '"submission-27b-smoke"', '"submission-37c-smoke"')
    text = text.replace('"sub27bsmoke', '"sub37csmoke')
    text = swap(text, '"sub37csmokeX", "sub37csmokeY")',
                '"sub37csmokeX", "sub37csmokeY")\n    TD_PREFIX = {g: "sub37csmoke" + g for g in "hpwxy"}')
    return text


edit('EXPERIMENT_TAG = "submission-29e"', params)

# Training data on train + dev, built by the same functions as the N data and the X / Y data.
i = code_with("x_claims, x_contexts, x_targets = ([column[j]")
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 本次：train＋dev 一起當訓練資料（建立方式與 N 組、X／Y 組完全相同，只是多了 dev 的 3,000 題）。
td_df = pd.concat([train_df, dev_df], ignore_index=True)
td_ranked = list(train_ranked) + list(dev_ranked)
assert len(td_df) == len(td_ranked) == len(train_df) + len(dev_df)
print("train＋dev（N 組的建立方式）：")
td_claims, td_contexts, td_targets = build_training(td_df, td_ranked, verbose=True, partial_nei=True)
td_originals = [row.claim for row in td_df.itertuples() if row.label.upper() == "NOT ENOUGH INFO" or find_gold_group(row) is not None]
assert td_claims[:len(td_originals)] == td_originals, "原始資料應排在最前面"
td_source = collections.defaultdict(set)
for row in td_df.itertuples():
    td_source[row.claim].add(row.label.upper())
td_drop = {j for j in range(len(td_originals), len(td_claims))
           if td_targets[j] == label_to_id["NOT ENOUGH INFO"] and "REFUTES" in td_source[td_claims[j]]}
tdx_claims, tdx_contexts, tdx_targets = ([column[j] for j in range(len(td_claims)) if j not in td_drop]
                                         for column in (td_claims, td_contexts, td_targets))
print(f"train＋dev：N 組資料 {len(nei_claims)} → {len(td_claims)} 筆；X／Y 組資料 {len(x_claims)} → {len(tdx_claims)} 筆（去掉由 refutes 產生的合成 NEI {len(td_drop)} 筆）")
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(td_claims)), TRAIN_LIMIT)
    td_claims, td_contexts, td_targets = ([column[j] for j in picked] for column in (td_claims, td_contexts, td_targets))
    picked = random.Random(SEED).sample(range(len(tdx_claims)), TRAIN_LIMIT)
    tdx_claims, tdx_contexts, tdx_targets = ([column[j] for j in picked] for column in (tdx_claims, tdx_contexts, tdx_targets))
'''.strip("\n").splitlines(keepends=True)})


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old + '''# 本次：同樣的方式與 seed，訓練資料改成 train＋dev。h、p＝H 方式；w、x、y＝W 方式（H＋OCNLI warm-up）。
TD_RUNS = [("h", "H", TD_PREFIX["h"], CLS_SEED, td_claims, td_contexts, td_targets, inference_fingerprint_20c, N_INPUTS[:2]),
           ("p", "H", TD_PREFIX["p"], P_SEED, td_claims, td_contexts, td_targets, inference_fingerprint_20c, N_INPUTS[:2]),
           ("w", "HN", TD_PREFIX["w"], CLS_SEED, td_claims, td_contexts, td_targets, inference_fingerprint_20c, N_INPUTS[:2]),
           ("x", "HN", TD_PREFIX["x"], CLS_SEED, tdx_claims, tdx_contexts, tdx_targets, inference_fingerprint_20c, N_INPUTS[:2]),
           ("y", "HN", TD_PREFIX["y"], P_SEED, tdx_claims, tdx_contexts, tdx_targets, inference_fingerprint_20c, N_INPUTS[:2])]
LLM_RUNS += [r for r in TD_RUNS if PART != "B" or r[0] in "xy"]
''')
    text = swap(text, '            assert SMOKE, f"{run_group} 組', '            assert SMOKE or run_group in "hpwxy", f"{run_group} 組')
    text = swap(text, '        if cache_path.exists():\n            llm_probs[model_name] = torch.load(',
                '        if run_group in "xy" and PART != "B" and not SMOKE and not cache_path.exists():   # 由另一張 GPU（part B）訓練：等它的快取\n'
                '            print(f"等待 part B 的快取：{cache_path.name}", flush=True)\n'
                '            while not cache_path.exists() and not PART_B_FAILED.exists():   # part B 失敗時由這裡自己訓練\n'
                '                time.sleep(60)\n'
                '            time.sleep(30)\n'
                '        if cache_path.exists():\n            llm_probs[model_name] = torch.load(')
    return text


edit("LLM_RUNS = [", runs)

if PART == "B":   # the other GPU: stop after the training cell
    del cells[code_with("LLM_RUNS = [") + 1:]
else:
    def evaluate(text):
        text = swap(text, 'for g in ("W", "K", "X", "Y"):',
                    'print("注意：h、p、w、x、y 用 train＋dev 訓練，它們（以及含它們的組合）的 dev 分數是訓練資料上的分數，不能當作成績。")\n'
                    'for g in ("W", "X", "Y", "h", "p", "w", "x", "y"):')
        text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                    'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n'
                    'SUB24E2, SUB27B2 = f"24e″（{ENCODER}＋L＋M＋h＋p＋w；dev 無效）", f"27b″（{ENCODER}＋L＋M＋x＋y；dev 無效）"\n'
                    'SUB28O2 = "28o″（24e″；24e″ 判 NEI 而 27b″ 不是時用 27b″；dev 無效）"\n'
                    'PRIMARY = "submission 37c（本次，29e 的規則、LLM 組用 train＋dev 重新訓練；dev 無效）"')
        text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                    'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n'
                    '        SUB24E2: ENCODER + "LMhpw", SUB27B2: ENCODER + "LMxy", SUB28O2: "OVR2", PRIMARY: "SWAPB"}')
        text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()
    p27b = _plain_group_mean(ENCODER + "LMXY", split)''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR2"):
        return _plain_group_mean(groups, split)
    g24, g27 = (V + "PW", "XY") if groups == "OVR" else ("hpw", "xy")
    p24 = _plain_group_mean(ENCODER + "LM" + g24, split).clone()
    p27b = _plain_group_mean(ENCODER + "LM" + g27, split)''')
        text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                    'def group_mean_swapb(split, base="OVR2"):\n    p = group_mean(base, split).clone()')
        text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                    '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                    '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
        text = swap(text, "    for name in (SUB24E, SUB27, SUB27B, PRIMARY):",
                    '    assert metrics[SUB29E]["strict_hits"] == 2350, "無法重現 29e 的 2350"\n'
                    "    for name in (SUB24E, SUB27B, SUB28O, SUB29E, SUB24E2, SUB27B2, SUB28O2, PRIMARY):")
        text = swap(text, 'upload = metrics[PRIMARY]["strict_hits"] >= threshold',
                    'upload = False   # dev 是本次的訓練資料：dev strict 無效，不套用上傳規則，也不更新 current_best.json\n'
                    'metrics["dev_scores_invalid"] = "h, p, w, x, y were trained on train + dev"')
        return text

    edit('PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"', evaluate)

    i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"' in "".join(c["source"]))
    cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
if not SMOKE:
    ref29e = pd.read_csv(OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv")
    assert to_labels(group_mean(arms[SUB29E], "test")) == ref29e["predicted_label"].tolist(), "無法重現 submission-29e.csv"
    print("29e 的 test 標籤重現 submission-29e.csv。")
    changed = (submission["predicted_label"] != ref29e["predicted_label"]).to_numpy()
    print("37c 與 29e 不同的 test 標籤：真實題", int(changed[~synthetic].sum()), "、樣板題", int(changed[synthetic].sum()))
    print(pd.crosstab(ref29e["predicted_label"][changed], submission["predicted_label"][changed]))
    print("test 標籤分佈（真實題）：29e", dict(ref29e["predicted_label"][~synthetic].value_counts()),
          "｜37c", dict(submission["predicted_label"][~synthetic].value_counts()))
'''.strip("\n").splitlines(keepends=True)})

    METHOD = ("29e 的規則（28o＋逐組替換偵測），但 H、P、W、X、Y 五個 LLM 組用 train＋dev 重新訓練（方式、seed、資料建立方式都相同，"
              "只是訓練資料多了 dev 的 3,000 題）；encoder（a）、L、M 沿用原本只用 train 訓練的模型。")
    cells[0]["source"] = f"""# CFEVER：Submission 37c — 用 train＋dev 重新訓練

本次：{METHOD}

**注意**：dev 是本次的訓練資料，所以新組與最終組合的 dev 分數不能當作成績，上傳規則不適用（不會更新 `current_best.json`）。
唯一的檢查是 public leaderboard。29e 本身由快取重建，必須重現 2350 與 `submission-29e.csv`。
""".splitlines(keepends=True)
    report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
    text = "".join(cells[report]["source"])
    text = text.replace(text.split("\n", 1)[0], "# Report — Submission 37c", 1)
    start = text.index("**方法**")
    end = text.index("\n", start)
    text = text[:start] + f"**方法**：{METHOD}證據沿用 submission 20c。dev 分數無效（dev 是訓練資料）。" + text[end:]
    cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
