# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission27d.ipynb: 27b + a character-diff hint in front of the evidence.

Sub 27's REFUTES -> NEI errors (168 on dev; 140 with the proof in the top 5) are mostly one-word / one-character swaps of a
true sentence (血紅素 vs 血清素, 搶匪 vs 資匪, 大理石 vs 大理高中, 盜賊 vs 知縣): the claim and the evidence overlap almost
completely, and the small model reads that as agreement. Here the swap is located for it: the claim is segmented and POS-tagged with CKIP (ckiplab/bert-base-chinese-ws/-pos),
aligned word by word with each evidence clause (difflib), and short same-kind content-word replacements (noun/noun, verb/verb,
number/number, or an adverb/negation change) next to matching words in the best-matching clauses are listed in front of the evidence, e.g. 【差異】石↔高中　. No hint when nothing qualifies.
(Unlike sub 26, which only marked uncovered claim spans, the hint pairs each claim piece with the evidence piece it replaces.)
Groups U (seed 2030) and Z (seed 2034): 27b's recipe and data (W recipe; REFUTES-derived synthetic NEI dropped) + the hint,
in training and at inference. 27b's X, Y are read from cache. Final (predeclared): a + L + M + U + Z.
References: 27 (a + L + M + W + K), 27b (a + L + M + X + Y), U alone, X alone. Upload rule: dynamic (current_best.json + 15).
Run from the project root:  python analysis/notebook_builders/build_nb27d.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission27d.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb27b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb27b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
code_idx = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
src = ["".join(cells[i]["source"]) for i in code_idx]
PARAM, XDATA, LLM, EVAL = 0, 5, 7, 9


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


src[PARAM] = swap(src[PARAM], 'EXPERIMENT_TAG = "submission-27b"', 'EXPERIMENT_TAG = "submission-27d"')
src[PARAM] = swap(src[PARAM], 'X_PREFIX, Y_PREFIX = "sub27bX", "sub27bY"',
                  'U_PREFIX, Z_PREFIX = "sub27dU", "sub27dZ"   # U、Z 組（本次）：27b 的方式與資料＋證據前的「差異」提示、seed 2030／2034\n'
                  'X_PREFIX, Y_PREFIX = "sub27bX", "sub27bY"')
src[PARAM] = swap(src[PARAM], 'SMOKE = os.environ.get("SUB27B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB27D_SMOKE") == "1"')
src[PARAM] = swap(src[PARAM], 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX, X_PREFIX, Y_PREFIX = (\n'
                  '        240, "submission-27b-smoke", "sub27bsmokeN", "sub27bsmokeP", "sub27bsmokeW", "sub27bsmokeK", "sub27bsmokeX", "sub27bsmokeY")',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX, W_PREFIX, K_PREFIX, X_PREFIX, Y_PREFIX, U_PREFIX, Z_PREFIX = (\n'
                  '        240, "submission-27d-smoke", "sub27dsmokeN", "sub27dsmokeP", "sub27dsmokeW", "sub27dsmokeK", "sub27dsmokeX", "sub27dsmokeY",\n'
                  '        "sub27dsmokeU", "sub27dsmoke")')

HINT_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# U、Z 組：在證據前加上「差異」提示。用 CKIP 的繁體中文斷詞與詞性標記（ckiplab/bert-base-chinese-ws、-pos；BERT-base，
# 於此下載），把 claim 與每一個證據子句以「詞」對齊（difflib），只保留前或後有相同詞夾住、且兩邊是同類實詞
# （名詞↔名詞、動詞↔動詞、數詞↔數詞，或副詞／否定的改變）的短替換（各 ≤ 2 詞）；取最相符的兩個子句，最多 3 組，
# 例如 【差異】盜賊↔知縣　；沒有符合的就不加。結果依內容存成快取。
import difflib
from transformers import AutoModelForTokenClassification
HINT_CACHE = OUTPUT_DIR / "cache" / "diff_hints"
HINT_CACHE.mkdir(parents=True, exist_ok=True)
CLAUSE_SPLIT = re.compile(r"[。；！？;!?：]")
PUNCT_TAG = re.compile(r"CATEGORY$")

def ckip_tag(texts, batch=128):
    # 回傳每一句的 [(詞, 詞性)]；兩個模型都是逐字標記（B／I 斷詞；詞性取詞首字）
    tok = AutoTokenizer.from_pretrained("bert-base-chinese")
    models = [AutoModelForTokenClassification.from_pretrained(f"ckiplab/bert-base-chinese-{m}").to(device).eval() for m in ("ws", "pos")]
    out = []
    for s in range(0, len(texts), batch):
        chars = [list(t.replace(" ", ""))[:500] or ["。"] for t in texts[s:s + batch]]
        enc = tok(chars, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        with torch.no_grad():
            preds = [m(**enc).logits.argmax(-1).cpu() for m in models]
        for b, cs in enumerate(chars):
            first = {}
            for k, w in enumerate(enc.word_ids(b)):
                if w is not None and w not in first:
                    first[w] = k
            words = []
            for i, c in enumerate(cs):
                k = first.get(i)
                ws = models[0].config.id2label[int(preds[0][b, k])] if k is not None else "I"
                pos = models[1].config.id2label[int(preds[1][b, k])] if k is not None else "FW"
                if ws == "B" or not words:
                    words.append([c, pos])
                else:
                    words[-1][0] += c
            out.append([tuple(w) for w in words])
    del models
    torch.cuda.empty_cache()
    return out

def coarse(p):
    if p.startswith("Neu") or p == "Nf":
        return "NUM"
    if p[0] == "N" and p not in ("Nh", "Ng"):
        return "N"
    return {"V": "V", "A": "A", "D": "D"}.get(p[0] if p[0] == "V" else p)

def word_pairs(claim_words, clause_words):
    cw, cp = zip(*[(w, coarse(p)) for w, p in claim_words if not PUNCT_TAG.search(p)]) if claim_words else ((), ())
    kept = [(w, coarse(p)) for w, p in clause_words if not PUNCT_TAG.search(p)]
    if not cw or not kept:
        return 0, []
    xw, xp = zip(*kept)
    sm = difflib.SequenceMatcher(None, cw, xw, autojunk=False)
    matched = sum(len("".join(cw[b.a:b.a + b.size])) for b in sm.get_matching_blocks())
    ops, out = sm.get_opcodes(), []
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag != "replace" or i2 - i1 > 2 or j2 - j1 > 2:
            continue
        if not ((k > 0 and ops[k - 1][0] == "equal") or (k + 1 < len(ops) and ops[k + 1][0] == "equal")):
            continue
        a, b = {c for c in cp[i1:i2] if c}, {c for c in xp[j1:j2] if c}
        if not (a & b) and "D" not in (a | b):
            continue
        pa, pb = "".join(cw[i1:i2]), "".join(xw[j1:j2])
        if pa != pb:
            out.append((pa, pb))
    return matched, out

def build_hints(claims, contexts):
    key = fingerprint("diff hints v1", list(claims), list(contexts))
    path = HINT_CACHE / f"hints_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    clauses = [[c for c in CLAUSE_SPLIT.split(x) if len(c.replace(" ", "")) > 1] for x in contexts]
    unique = sorted({t for cl in clauses for t in cl} | set(claims))
    tagged = dict(zip(unique, ckip_tag(unique)))
    hints = []
    for claim, cl in zip(claims, clauses):
        scored = []
        for c in cl:
            m, pairs = word_pairs(tagged[claim], tagged[c])
            if m >= max(3, 0.35 * len(claim.replace(" ", ""))) and pairs:
                scored.append((m, pairs))
        seen, picked = set(), []
        for _, pairs in sorted(scored, key=lambda t: -t[0])[:2]:
            for p in pairs:
                if p not in seen:
                    seen.add(p)
                    picked.append(p)
        hints.append("【差異】" + "；".join(f"{a}↔{b}" for a, b in picked[:3]) + "　" if picked else "")
    path.write_text(json.dumps(hints, ensure_ascii=False), encoding="utf-8")
    return hints

started = time.time()
u_claims, u_targets = x_claims, x_targets
u_contexts = [h + x for h, x in zip(build_hints(x_claims, x_contexts), x_contexts)]
u_dev_contexts = [h + x for h, x in zip(build_hints(list(dev_df["claim"]), dev_contexts_20c), dev_contexts_20c)]
u_test_contexts = [h + x for h, x in zip(build_hints(list(test_df["claim"]), test_contexts_20c), test_contexts_20c)]
print(f"差異提示：{time.time() - started:.0f} 秒")
inference_fingerprint_u = fingerprint("sub20c diff hint", list(dev_df["claim"]), u_dev_contexts, list(test_df["claim"]), u_test_contexts)
U_INPUTS = [("dev", dev_df, u_dev_contexts), ("test", test_df, u_test_contexts)]
by_label = collections.defaultdict(list)
for x, t in zip(u_contexts, u_targets):
    by_label[labels[t]].append(x.startswith("【差異】"))
print("加上差異提示的比例（訓練）：", {k: f"{sum(v) / len(v):.1%}" for k, v in by_label.items()},
      "｜dev：", f"{sum(x.startswith('【差異】') for x in u_dev_contexts) / len(u_dev_contexts):.1%}")
for c, x in list(zip(u_claims, u_contexts))[:2000]:
    if x.startswith("【差異】"):
        print("範例：", c[:60], "→", x[:x.index("　") + 1])
        break
'''

src[LLM] = swap(src[LLM],
                'LLM_RUNS.append(("X", "HN", X_PREFIX, CLS_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
                'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次',
                'LLM_RUNS.append(("X", "HN", X_PREFIX, CLS_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 27b（讀取快取）\n'
                'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # submission 27b（讀取快取）\n'
                'LLM_RUNS.append(("U", "HN", U_PREFIX, CLS_SEED, u_claims, u_contexts, u_targets, inference_fingerprint_u, U_INPUTS))   # 本次\n'
                'LLM_RUNS.append(("Z", "HN", Z_PREFIX, P_SEED, u_claims, u_contexts, u_targets, inference_fingerprint_u, U_INPUTS))   # 本次')
src[LLM] = swap(src[LLM], 'assert SMOKE or run_group in ("X", "Y")', 'assert SMOKE or run_group in ("U", "Z")')
src[LLM] = swap(src[LLM], 'os.environ.get("SUB27B_WAIT_FOR")', 'os.environ.get("SUB27D_WAIT_FOR")')

src[EVAL] = swap(src[EVAL], 'PRIMARY = f"submission 27b（本次，{ENCODER}＋L＋M＋X＋Y）"',
                 'SUB27B = f"submission 27b（{ENCODER}＋L＋M＋X＋Y）"\n'
                 'PRIMARY = f"submission 27d（本次，{ENCODER}＋L＋M＋U＋Z）"')
src[EVAL] = swap(src[EVAL], 'PRIMARY: ENCODER + "LMXY", "X 單獨": "X", "Y 單獨": "Y", "W 單獨": "W", "K 單獨": "K"}',
                 'SUB27B: ENCODER + "LMXY", PRIMARY: ENCODER + "LMUZ", "U 單獨": "U", "Z 單獨": "Z", "X 單獨": "X", "W 單獨": "W"}')
src[EVAL] = swap(src[EVAL], 'for g in ("X", "Y", "W", "K"):', 'for g in ("U", "Z", "X", "Y"):')
src[EVAL] = swap(src[EVAL], '    for name in (SUB27, PRIMARY, "X 單獨", "W 單獨"):',
                 '    sub27b_diag = json.loads(find_output("submission-27b-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub27b_key = next(k for k in sub27b_diag if k.startswith("submission 27b（本次"))\n'
                 '    assert sub27b_diag[sub27b_key]["strict_hits"] == metrics[SUB27B]["strict_hits"], "無法重現 submission 27b 的結果"\n'
                 '    for name in (SUB27, SUB27B, PRIMARY, "U 單獨", "X 單獨"):')
for i, text in zip(code_idx, src):
    cells[i]["source"] = text.splitlines(keepends=True)
cells.insert(code_idx[XDATA] + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": HINT_CELL.strip("\n").splitlines(keepends=True)})


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 27d — 27b＋證據前的「差異」提示（U、Z 組）

submission 27 的 refutes→NEI 錯誤（dev 168 題，其中 140 題證明句在前 5 句中）大多是把真實句子換掉一個詞或一個字
（血紅素／血清素、搶匪／資匪、大理石／大理高中、盜賊／知縣）：claim 與證據幾乎完全重疊，小模型把它當成一致。
本次替模型找出這個替換：用 CKIP 斷詞與詞性標記，claim 與每一個證據子句以詞對齊，把前後有相同詞夾住、兩邊同類實詞的短替換列在證據前，例如 `【差異】盜賊↔知縣　`；
沒有符合的就不加。（與 submission 26 不同：26 只標出證據沒有涵蓋的 claim 片段，本次把 claim 的片段與它在證據中的對應片段配成一對。）

**事先固定**：U、Z 組＝27b 的方式與資料（W 方式；去掉由 refutes claim 產生的合成 NEI）＋差異提示（訓練與推論都加）、seed 2030／2034；
27b 的 X、Y 組讀取快取。最終預測＝a＋L＋M＋U＋Z。參考：27、27b、U 單獨、X 單獨。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\nU、Z 組各兩個模型（各含 OCNLI warm-up），單張 GPU 依序約 6.5 小時。`SUB27D_SMOKE=1` 是快速測試。")
llm_md = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 5."))
set_md(llm_md, "## 5. Mini LLM 分類器：U、Z 組新訓練；27b 的 X、Y 與其餘各組讀取快取")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"])
text = swap(text, "# Report — Submission 27b", "# Report — Submission 27d")
text = swap(text, "（X：seed 2030；Y：seed 2034）", "，並在證據前加上以 CKIP 斷詞與詞性標記、claim 與證據以詞對齊得到的「差異」提示（U：seed 2030；Z：seed 2034）")
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
