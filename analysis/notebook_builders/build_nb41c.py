# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 41c: 29e + a conservative rule-feature check after validator 40.

Everything up to validator 40 is notebook 40 (fold models 39a / 39b and the four encoder validators are read from
cache when present). New: for the claims validator 40 judges (28o top-two margin < 0.5, 29e's label among the two),
21 rule features per claim (character-bigram Jaccard and coverage, CKIP POS class of the claim words that are missing
from the evidence, number and negation mismatch) are combined with validator 40's probabilities and group Y's
Qwen3.5-0.8B probabilities by a small gradient-boosting model fitted on dev (gold label = which of the two candidates).
Rule (the most conservative arm of the CPU sweep): re-judge only where the margin < 0.2, and switch 29e's label only
when the model gives the other candidate >= 0.8. Dev is scored by 5-fold cross-validation (folds by id block of 20,
5 seeds); test uses the mean of 5 seeds fitted on all of dev. Upload rule: dev strict >= current best + 15 (2363).
Run from the project root:  python analysis/notebook_builders/build_nb41c.py [--force] [--out PATH]
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_nb38 as b38  # noqa: E402

argv, sys.argv = sys.argv, sys.argv[:1]          # build_nb40 reads --out at import time
b40 = runpy.run_path(str(Path(__file__).with_name("build_nb40.py")), run_name="lib")
sys.argv = argv
lib = b40["lib"]
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission41c.ipynb")
swap = b40["swap"]

SETUP = b40["SETUP"]
SETUP = swap(SETUP, 'EXPERIMENT_TAG = "submission-40"', 'EXPERIMENT_TAG = "submission-41c"')
SETUP = swap(SETUP, 'SMOKE = os.environ.get("SUB40_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB41C_SMOKE") == "1"')
SETUP = swap(SETUP, '"submission-40-smoke"', '"submission-41c-smoke"')
SETUP = swap(SETUP, 'ENC_VAL_PREFIX = "sub40smoke" if SMOKE else "sub40"', 'ENC_VAL_PREFIX = "sub41csmoke" if SMOKE else "sub40"   # 完整執行時讀取 40 的快取')
SETUP += '''
# 41c（事先固定＝CPU 測試中最保守的一組）：margin < HARD_MARGIN 才重新判斷；另一個標籤 >= RULE_SHARE 才改判。
RULE_SHARE, RULE_SEEDS, RULE_FOLDS, RULE_ROUNDS = 0.8, 5, 5, 120
RULE_XGB = dict(objective="binary:logistic", verbosity=0, nthread=8, eta=0.05, max_depth=3, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=5)
CKIP_WS, CKIP_POS, CKIP_TOKENIZER = "ckiplab/bert-base-chinese-ws", "ckiplab/bert-base-chinese-pos", "bert-base-chinese"
'''

RULE = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 規則特徵：claim 與證據的字元 bigram 相似度、claim 中「證據裡找不到的詞」的詞性（CKIP 斷詞＋詞性標註，bert-base，約 1 億參數）、
# 數字與否定詞是否對不上。只計算驗證器判斷的題目（dev／test）。
from transformers import AutoModelForTokenClassification
ckip_tok = None   # 只有在沒有特徵快取時才載入 CKIP（Kaggle 上沒有網路）

def ckip_load(name):
    model = AutoModelForTokenClassification.from_pretrained(name).to(device).eval()
    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
    return model

def char_labels(model, texts):
    chars = [list(t[:500]) for t in texts]
    enc = ckip_tok(chars, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        ids = model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).cpu()
    out = []
    for b, cs in enumerate(chars):
        lab = {}
        for k, w in enumerate(enc.word_ids(b)):
            if w is not None and w not in lab:
                lab[w] = model.config.id2label[int(ids[b, k])]
        out.append([lab.get(i, "B") for i in range(len(cs))])
    return chars, out

def pos_tag(texts):
    """回傳每個 claim 的 [(詞, 詞性), ...]。"""
    global ckip_tok
    ckip_tok = AutoTokenizer.from_pretrained(CKIP_TOKENIZER)
    ws_model, pos_model = ckip_load(CKIP_WS), ckip_load(CKIP_POS)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    result = [None] * len(texts)
    for start in range(0, len(order), 128):
        ids = order[start:start + 128]
        chars, ws = char_labels(ws_model, [texts[i] for i in ids])
        _, pos = char_labels(pos_model, [texts[i] for i in ids])
        for i, cs, w, p in zip(ids, chars, ws, pos):
            words = []
            for k, (c, l) in enumerate(zip(cs, w)):
                if l == "B" or not words:
                    words.append([c, p[k]])
                else:
                    words[-1][0] += c
            result[i] = [(a, b) for a, b in words]
    del ws_model, pos_model
    torch.cuda.empty_cache()
    return result

bg = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
NEG = "不沒没非未無无否"
def pos_class(pos):
    if pos.startswith("Neu") or pos in ("Nd", "Neqa", "Nf"): return 0      # 數字／日期／量詞
    if pos in ("Nb", "Nc"): return 1                                        # 專有名詞／地名
    if pos.startswith("Na") or pos in ("Ncd", "Nv"): return 2               # 普通名詞
    if pos.startswith("V") and pos not in ("VH", "VI"): return 3            # 動詞
    if pos in ("VH", "VI", "A", "D", "Dfa"): return 4                       # 形容詞／副詞
    return 5

def rule_features(claim, context, sentences, tagged):
    c, x = to_simplified(claim), to_simplified(context)
    ss = [to_simplified(s) for s in sentences] or [""]
    cb, xb = bg(c), bg(x)
    cov = [len(cb & bg(s)) / max(len(cb), 1) for s in ss]
    miss = [(to_simplified(w), p) for w, p in tagged if not re.fullmatch(r"\W+", w) and to_simplified(w) not in x]
    by_class = [0] * 6
    for w, p in miss:
        by_class[pos_class(p)] += 1
    nwords = sum(1 for w, p in tagged if not re.fullmatch(r"\W+", w))
    cnum, xnum = set(re.findall(r"\d+", c)), set(re.findall(r"\d+", x))
    best = ss[int(np.argmax(cov))]
    neg_c, neg_s = sum(c.count(n) for n in NEG), sum(best.count(n) for n in NEG)
    return [len(cb & xb) / max(len(cb | xb), 1), len(cb & xb) / max(len(cb), 1), max(cov), float(np.mean(cov)),
            len(miss), len(miss) / max(nwords, 1), sum(len(w) for w, _ in miss) / max(len(c), 1), *by_class,
            len(cnum - xnum), float(bool(cnum - xnum) and bool(xnum - cnum)), len(cnum),
            neg_c, neg_s, float((neg_c > 0) != (neg_s > 0)), len(c), nwords]

# 特徵存成快取（以 claim、證據與設定的 fingerprint 命名）：有快取時不需要 CKIP 模型與 OpenCC（Kaggle 上沒有網路）。
RULE_DIR = OUTPUT_DIR / "cache" / "rule_step"
RULE_DIR.mkdir(parents=True, exist_ok=True)
RULE_TAG = "smoke" if SMOKE else "41c"
RULE_F = {}
for sp, (cand, pairs, confs, mg) in CAND.items():
    sentences = [[page_sentences[p][s] for p, s in EV[sp][i][:5]] for i in cand]
    fp = fingerprint("rule features v1", CKIP_WS, CKIP_POS, NEG, cand, [CLAIMS[sp][i] for i in cand], [CTX[sp][i] for i in cand], sentences)
    cache_path = RULE_DIR / f"rule_features_{RULE_TAG}_{sp}_{fp}.json"
    if cache_path.exists():
        RULE_F[sp] = {int(k): v for k, v in json.loads(cache_path.read_text(encoding="utf-8")).items()}
        print("讀取快取：", cache_path.name)
    else:
        tagged = pos_tag([CLAIMS[sp][i] for i in cand])
        RULE_F[sp] = {i: [float(v) for v in rule_features(CLAIMS[sp][i], CTX[sp][i], ss, t)] for i, ss, t in zip(cand, sentences, tagged)}
        cache_path.write_text(json.dumps(RULE_F[sp]), encoding="utf-8")
    assert list(RULE_F[sp]) == list(cand)
    print(sp, "：規則特徵", len(RULE_F[sp]), "題 ×", len(next(iter(RULE_F[sp].values()))), "個特徵")
'''

FINAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 最後一步：gradient boosting 結合「Y 組 Qwen3.5-0.8B 的兩個機率、驗證器 40 的兩個機率、28o margin、規則特徵」，
# 在 dev 上學「兩個候選中哪一個是標準答案」。dev 分數用 5-fold cross-validation（依 id 每 20 題一組分 fold）；
# test 用全部 dev 訓練（5 個 seed 平均）。
def design(sp):
    cand, pairs, confs, mg = CAND[sp]
    rows = []
    for i, (a, b), (ca, cb) in zip(cand, pairs, confs):
        vp = V[sp]["rows"][i][1]
        rows.append([ca, cb, ca - cb, float((a, b) == (0, 1)), float((a, b) == (0, 2)), float((a, b) == (1, 2)),
                     float(vp[0]), float(vp[1]), float(mg[i])] + RULE_F[sp][i])
    return np.array(rows, dtype=np.float32)

X = {sp: design(sp) for sp in CAND}
d_cand, d_pairs = CAND["dev"][0], CAND["dev"][1]
ok = np.array([int(gold[i]) in p for i, p in zip(d_cand, d_pairs)])                      # 標準答案在兩個候選之中
y = np.array([p.index(int(gold[i])) if int(gold[i]) in p else 0 for i, p in zip(d_cand, d_pairs)])
# 模型的輸出機率存成快取（與其他模型相同的作法）：有快取時不需要重新訓練，結果也不受 xgboost 版本影響。
step_fp = fingerprint("rule step v1", RULE_XGB, RULE_ROUNDS, RULE_SEEDS, RULE_FOLDS, BLOCK, [x.tolist() for x in X.values()],
                      ok.tolist(), y.tolist(), [int(r["id"]) for r in dev])
step_path = RULE_DIR / f"rule_step_{RULE_TAG}_{step_fp}.json"
STEP = json.loads(step_path.read_text(encoding="utf-8")) if step_path.exists() else None
if STEP is None:
    import xgboost as xgb
    fit = lambda rows, seed: xgb.train(dict(RULE_XGB, seed=seed), xgb.DMatrix(X["dev"][rows], label=y[rows]), RULE_ROUNDS)
else:
    print("讀取快取：", step_path.name)

def apply_rule(sp, prob, max_margin, share):
    """prob＝第二個候選是答案的機率。margin < max_margin 才重新判斷；另一個標籤 >= share 才改判。"""
    pred = BASE[sp].clone()
    cand, pairs, _, mg = CAND[sp]
    for n, (i, pair) in enumerate(zip(cand, pairs)):
        if mg[i] >= max_margin:
            continue
        cur = int(pred[i])
        other = pair[1] if cur == pair[0] else pair[0]
        if (prob[n] if other == pair[1] else 1 - prob[n]) >= share:
            pred[i] = other
    return pred

blocks = np.array([r["id"] for r in dev]) // BLOCK
cv_probs = [np.array(p) for p in STEP["cv_probs"]] if STEP else []
for seed in range(0 if STEP else RULE_SEEDS):
    rng = np.random.RandomState(seed)
    unique_blocks = np.unique(blocks[d_cand])
    rng.shuffle(unique_blocks)
    fold_of = {b: n % RULE_FOLDS for n, b in enumerate(unique_blocks)}
    fk = np.array([fold_of[blocks[i]] for i in d_cand])
    prob = np.zeros(len(d_cand))
    for k in range(RULE_FOLDS):
        if (fk == k).any():
            prob[fk == k] = fit((fk != k) & ok, seed).predict(xgb.DMatrix(X["dev"][fk == k]))
    cv_probs.append(prob)

base = BASE["dev"]
def dev_arm(max_margin, share):
    out = []
    for prob in cv_probs:
        pred = apply_rule("dev", prob, max_margin, share)
        fixed = int(((pred == gold) & found & ~((base == gold) & found)).sum())
        broken = int(((base == gold) & found & ~((pred == gold) & found)).sum())
        out.append((strict(pred), int((pred != base).sum()), fixed, broken))
    return out

diag = {"29e": {"strict_hits": strict(base)}}
PRIMARY = f"primary: margin < {HARD_MARGIN}, switch at >= {RULE_SHARE}"
arms = [(PRIMARY, HARD_MARGIN, RULE_SHARE)] + [(f"margin < {m}, >= {s}", m, s) for m in (0.05, 0.1, 0.2) for s in (0.5, 0.7, 0.8)
                                               if (m, s) != (HARD_MARGIN, RULE_SHARE)]
for name, mx, share in arms:
    res = dev_arm(mx, share)
    hits = [r[0] for r in res]
    diag[name] = {"strict_hits_per_seed": hits, "strict_hits_mean": float(np.mean(hits)),
                  "changed_mean": float(np.mean([r[1] for r in res])), "fixed_mean": float(np.mean([r[2] for r in res])),
                  "broken_mean": float(np.mean([r[3] for r in res]))}
    print(f"  {name:38s} dev strict（CV，{RULE_SEEDS} seeds）{hits} 平均 {np.mean(hits):.1f}（29e 2350）｜"
          f"改判 {np.mean([r[1] for r in res]):.1f}，修正 {np.mean([r[2] for r in res]):.1f}，弄錯 {np.mean([r[3] for r in res]):.1f}")

best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
bar = best["dev_strict"] + best["margin"]
primary = int(np.floor(diag[PRIMARY]["strict_hits_mean"]))
upload = primary >= bar and not SMOKE
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {bar}；本次（CV 平均）{primary}：", "達標" if upload else "未達標")

# test：全部 dev（標準答案在候選之中的題目）訓練，5 個 seed 的機率平均
if STEP:
    test_prob = np.array(STEP["test_prob"])
else:
    test_prob = np.mean([fit(ok, seed).predict(xgb.DMatrix(X["test"])) for seed in range(RULE_SEEDS)], 0)
    step_path.write_text(json.dumps({"cv_probs": [[float(v) for v in p] for p in cv_probs], "test_prob": [float(v) for v in test_prob]}), encoding="utf-8")
tpred = apply_rule("test", test_prob, HARD_MARGIN, RULE_SHARE)
ev29 = {int(row["id"]): row["predicted_evidence"] for row in sub29e}
out_rows = []
for n, row in enumerate(test):
    lab = labels[int(tpred[n])]
    evid = ev29[row["id"]] if lab == test29e[n] else json.dumps([] if lab == "NOT ENOUGH INFO" else [list(e) for e in EV["test"][n][:5]], ensure_ascii=False)
    out_rows.append((row["id"], lab, evid))
changed_rows = [(row["id"], test29e[n], out_rows[n][1], row["claim"]) for n, row in enumerate(test) if out_rows[n][1] != test29e[n]]
print("test 與 29e 不同的標籤：", len(changed_rows))
for item in changed_rows:
    print("   ", item)
with (OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "predicted_label", "predicted_evidence"])
    w.writerows(out_rows)
diag["upload"] = upload
diag["test_labels_changed_vs_29e"] = len(changed_rows)
diag["test_changes"] = [list(item[:3]) for item in changed_rows]
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1), encoding="utf-8")
print("已寫出", OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv")
'''

INTRO = """# CFEVER：Submission 41c — 29e＋保守的規則特徵檢查

前半與 submission 40 相同（39a／39b 的 fold 模型與四個 encoder 驗證器；有快取時直接讀取）。新增最後一步：
對驗證器判斷的題目計算 21 個規則特徵（字元 bigram Jaccard／覆蓋率、claim 中證據找不到的詞的 CKIP 詞性、數字與否定詞是否對不上），
與驗證器 40 的機率、Y 組 Qwen3.5-0.8B 的機率一起交給 gradient boosting（在 dev 上訓練）。

**規則（CPU 測試中最保守的一組）**：28o 前兩名差距 < 0.2 才重新判斷；另一個標籤 ≥ 0.8 才改判，其餘與 29e 完全相同。
dev 分數是 5-fold cross-validation（5 個 seed）；test 用全部 dev 訓練。上傳門檻：dev strict ≥ 目前最佳＋15（2363）。
"""

REPORT = """# Report — Submission 41c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

（完整報告見 analysis/kaggle/report_41c.md；Kaggle 版 notebook 會放入全文。）
"""

if __name__ == "__main__":
    cells = [b38.cell("markdown", INTRO), b38.cell("code", SETUP), b38.cell("code", lib["DATA"]),
             b38.cell("code", lib["TRAINDATA"]), b38.cell("code", lib["PARTIAL"]), b38.cell("code", lib["LLM"]),
             b38.cell("code", lib["FOLDS_CELL"]), b38.cell("code", b38.LOADER), b38.cell("code", lib["VAL_DATA"]),
             b38.cell("code", b40["ENC_VAL"]), b38.cell("code", RULE), b38.cell("code", FINAL), b38.cell("markdown", REPORT)]
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
    b38.write(cells, OUT)
