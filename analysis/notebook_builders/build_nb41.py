# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission41a.ipynb / 41b.ipynb: one new group in place of W in 29e's rule.

Both use the W recipe and seed (24e: H + OCNLI warm-up, N data, seed 2030), so the new group vs W is a clean comparison.
  41a (group J, soft REFUTES / NEI targets; AmbiFC, Glockner et al. TACL 2024; label-noise study arXiv 2506.13342):
      W's data, but the CFEVER loss uses soft targets on the REFUTES / NEI boundary only: refutes -> (0, 0.85, 0.15),
      NEI -> (0, 0.15, 0.85), supports stays one-hot. The OCNLI warm-up is unchanged (hard labels).
  41b (group D, NEI by deleting part of an evidence sentence; Atanasova et al., TACL 2022): W's data, but up to 3,000 of
      the synthetic NEI examples are replaced by NEI examples made from SUPPORTS claims: one clause of a gold evidence
      sentence that holds claim content found nowhere else in the context is deleted (the rest of the sentence stays).
  42t (group U): 42's VitaminC pairs machine-translated to Chinese (Helsinki-NLP/opus-mt-en-zh, a 78M Marian
      translation model, not an LLM; OpenCC s2t), keeping only pairs whose translation keeps every number and ends
      in a complete sentence, and cases whose translated evidence texts stay near-identical (difflib ratio >= 0.6).
  42 (group V, VitaminC warm-up; Schuster et al., NAACL 2021): W's data and recipe, but the warm-up set is OCNLI
      (entailment / contradiction) plus up to 30,000 VitaminC pairs from real Wikipedia revisions (English; contrastive
      cases only, i.e. a case_id whose pairs carry at least two different labels; all three labels kept).
Fixed in advance: primary = 29e's rule (28o + swap detector) with the new group in place of W in 24e. Bar: current_best + 15.
Run from the project root:  python analysis/notebook_builders/build_nb41{a,b}.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = globals().get("VARIANT", "a")         # "a" = 41a (soft R/N targets), "b" = 41b (clause-deletion NEI), "v" = 42 (VitaminC)
TAG, G = {"a": "41a", "b": "41b", "v": "42", "t": "42t"}[VARIANT], {"a": "J", "b": "D", "v": "V", "t": "U"}[VARIANT]
RECIPE = {"a": "HNS", "b": "HN", "v": "HNV", "t": "HNV"}[VARIANT]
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
DATA_A = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 41a：REFUTES／NEI 之間的 soft target（AmbiFC；label noise 研究估計約 16% 的題目標錯或模稜兩可）。
# CFEVER 的訓練：refutes → (0, 0.85, 0.15)、NEI → (0, 0.15, 0.85)、supports 不變；OCNLI warm-up 仍用一般標籤。
SOFT_RN = 0.15   # 事先固定
SOFT_RN_MATRIX = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1 - SOFT_RN, SOFT_RN], [0.0, SOFT_RN, 1 - SOFT_RN]])
RECIPE_FP["HNS"] = RECIPE_FP["HN"] + ("soft R/N targets", SOFT_RN)
e_claims, e_contexts, e_targets = nei_claims, nei_contexts, nei_targets   # 與 W 組相同的資料（smoke 時已抽樣）
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())},
      "｜soft target：", SOFT_RN_MATRIX.tolist())
"""
DATA_B = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 41b：刪掉證據句的一部分 → NEI（Atanasova et al., TACL 2022 的 omission）。只用 SUPPORTS claim：
# 在標準證據句中找一個子句（以，、；。分開），它含有 claim 的內容（字元 bigram，不含頁面標題），而且這些內容在
# 證據的其他地方都找不到；刪掉這個子句（句子其餘部分保留），標成 NEI。取代 W 組資料中同樣數量的合成 NEI，類別數量不變。
DEL_MAX = 3000   # 事先固定
CLAUSE = re.compile(r"[^，,；;、。]+[，,；;、。]?")
def _bigrams(text):
    text = re.sub(r"\s", "", text)
    return {text[k:k + 2] for k in range(len(text) - 1)}
def build_context_override(evidence, override):
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(override.get((page, sid), page_sentences[page][sid]) for sid in sentence_ids))
    return " ".join(parts)
_tr = train_df.reset_index(drop=True)
_cands = [i for i, row in enumerate(_tr.itertuples()) if row.label.upper() == "SUPPORTS" and find_gold_group(row) is not None]
random.Random(SEED + 41).shuffle(_cands)
del_c, del_x, del_examples = [], [], []
for i in _cands:
    if len(del_c) >= DEL_MAX:
        break
    row = _tr.iloc[i]
    group = find_gold_group(row)
    evidence = [tuple(e) for e in gold_first_evidence(group, train_ranked[i])]
    gold = list(dict.fromkeys((item[2], item[3]) for item in group))
    claim_bg = _bigrams(row.claim) - _bigrams("".join(base_title(p) for p, _ in evidence))
    best = None
    for p, s in gold:
        clauses = CLAUSE.findall(page_sentences[p][s])
        if len(clauses) < 2:
            continue
        others = _bigrams("".join(page_sentences[q][t] for q, t in evidence if (q, t) != (p, s)))
        for k, clause in enumerate(clauses):
            rest = "".join(clauses[:k] + clauses[k + 1:])
            uniq = (claim_bg & _bigrams(clause)) - _bigrams(rest) - others
            if len(uniq) >= 2 and (best is None or len(uniq) > best[0]):
                best = (len(uniq), p, s, rest, clause)
    if best is None:
        continue
    _, p, s, rest, clause = best
    rest = rest.rstrip("，,；;、")
    if not rest.endswith("。"):
        rest += "。"
    del_c.append(row.claim)
    del_x.append(build_context_override(evidence, {(p, s): rest}))
    if len(del_examples) < 4:
        del_examples.append((row.claim, clause, rest[:80]))
print(f"41b：由 {len(_cands)} 個 SUPPORTS claim 中做出 {len(del_c)} 筆「刪掉部分證據句 → NEI」")
for claim, clause, rest in del_examples:
    print("  ", claim, "｜刪掉：", clause, "｜剩下：", rest, "…")
_syn = [j for j in range(n_original, len(full_claims)) if full_targets[j] == nei_id]
_drop = set(random.Random(SEED + 42).sample(_syn, len(del_c)))
_keep = [j for j in range(len(full_claims)) if j not in _drop]
e_claims = [full_claims[j] for j in _keep] + del_c
e_contexts = [full_contexts[j] for j in _keep] + del_x
e_targets = [full_targets[j] for j in _keep] + [nei_id] * len(del_c)
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(e_claims)), TRAIN_LIMIT)
    e_claims, e_contexts, e_targets = ([column[j] for j in picked] for column in (e_claims, e_contexts, e_targets))
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())})
"""
DATA_V = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 42：VitaminC（Schuster et al., NAACL 2021）加入 warm-up。VitaminC 的 claim／證據來自真實的 Wikipedia 修訂：
# 同一個 case 的證據只差一個事實，標籤就不同，正好是 CFEVER 剩下的錯誤（只差一個詞的 refutes／NEI）。
# 只用真實修訂（revision_type == "real"；不用 synthetic），只用至少有兩種標籤的 case，三種標籤都保留；英文原文（Qwen 讀得懂），不翻譯。
VIT_URL = "https://huggingface.co/datasets/tals/vitaminc/resolve/main/train.jsonl"
VIT_MAX = 30000   # 事先固定：約與 OCNLI 的 entailment／contradiction 同量
def load_vitaminc():
    path = OUTPUT_DIR / "data" / "vitaminc" / "train.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        import requests
        response = requests.get(VIT_URL, timeout=600)
        response.raise_for_status()
        path.write_bytes(response.content)
        print("已下載 VitaminC：", VIT_URL, "→", path)
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    rows = [r for r in rows if r["revision_type"] == "real" and r["label"].upper() in label_to_id]
    by_case = collections.defaultdict(list)
    for r in rows:
        by_case[r["case_id"]].append(r)
    cases = sorted(c for c, rs in by_case.items() if len({r["label"] for r in rs}) >= 2)
    random.Random(SEED + 42).shuffle(cases)
    picked = []
    for c in cases:
        if len(picked) >= VIT_MAX:
            break
        picked += by_case[c]
    picked = picked[:VIT_MAX]
    return [r["evidence"] for r in picked], [r["claim"] for r in picked], [label_to_id[r["label"].upper()] for r in picked], [r["case_id"] for r in picked]
*vit, vit_case = load_vitaminc()
vit = tuple(vit)
__TRANS__warm = tuple(list(a) + list(b) for a, b in zip(ocnli["train"], vit))
order = list(range(len(warm[2])))
random.Random(SEED + 43).shuffle(order)
warm = tuple([column[j] for j in order] for column in warm)
if TRAIN_LIMIT:
    warm = tuple(column[:TRAIN_LIMIT] for column in warm)
RECIPE_FP["HNV"] = RECIPE_FP["HN"] + ("VitaminC real contrastive warm-up", VIT_URL, VIT_MAX, fingerprint(vit))   # 42t：vit 是譯文，fingerprint 不同
e_claims, e_contexts, e_targets = nei_claims, nei_contexts, nei_targets   # 與 W 組相同的 CFEVER 資料（smoke 時已抽樣）
print("VitaminC：", len(vit[2]), {labels[k]: v for k, v in sorted(collections.Counter(vit[2]).items())},
      "｜warm-up 合計：", len(warm[2]), {labels[k]: v for k, v in sorted(collections.Counter(warm[2]).items())})
print("範例：證據＝", vit[0][0][:120], "／敘述＝", vit[1][0], "→", labels[vit[2][0]])
"""
TRANS = r'''
# 42t：把上面選出的 VitaminC 翻成中文（Helsinki-NLP/opus-mt-en-zh：7,800 萬參數的 Marian 翻譯模型，不是 LLM），再用 OpenCC 轉繁體。
# 事先固定的過濾：(1) 原文的每個數字都出現在譯文中；(2) 譯文以完整的句子結尾（不以逗號等結尾，避免翻譯中途停止而漏掉內容）；
# (3) 同一個 case 中不同的證據，譯文仍然幾乎相同（difflib ratio ≥ 0.6），保留「只差一個事實」的性質。
MT_MODEL, MT_BEAMS, MT_MIN_RATIO = "Helsinki-NLP/opus-mt-en-zh", 4, 0.6
import difflib
from transformers import MarianMTModel, MarianTokenizer
texts = sorted(set(vit[0]) | set(vit[1]))
mt_path = OUTPUT_DIR / "data" / "vitaminc" / f"zh_{fingerprint(MT_MODEL, MT_BEAMS, texts)}.json"
if mt_path.exists():
    zh = json.loads(mt_path.read_text(encoding="utf-8"))
else:
    mt_tok = MarianTokenizer.from_pretrained(MT_MODEL)
    mt = MarianMTModel.from_pretrained(MT_MODEL).to(device).eval()
    assert sum(p.numel() for p in mt.parameters()) < MAX_PARAMETERS
    if device.type == "cuda":
        mt = mt.half()
    zh, order = {}, sorted(range(len(texts)), key=lambda k: len(texts[k]))
    started = time.time()
    for start in range(0, len(order), 64):
        batch = [texts[k] for k in order[start:start + 64]]
        with torch.no_grad():
            enc = mt_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            out = mt.generate(**enc, num_beams=MT_BEAMS, max_new_tokens=320)
        for src, tgt in zip(batch, mt_tok.batch_decode(out, skip_special_tokens=True)):
            zh[src] = to_traditional(tgt)
    mt_path.write_text(json.dumps(zh, ensure_ascii=False), encoding="utf-8")
    print(f"已翻譯 {len(texts)} 句：{(time.time() - started) / 60:.1f} 分鐘 → {mt_path.name}")
    del mt
    if device.type == "cuda":
        torch.cuda.empty_cache()
digits = lambda text: re.findall(r"\d+", text.replace(",", ""))
def good(src):
    tgt = zh[src].strip()
    return all(d in tgt.replace(",", "") for d in digits(src)) and not re.search(r"[，,、：:；;（(]$", tgt) and len(tgt) >= 4
_by_case = collections.defaultdict(list)
for n, cid in enumerate(vit_case):
    _by_case[cid].append(n)
keep = []
for cid, rows in _by_case.items():
    if not all(good(vit[0][n]) and good(vit[1][n]) for n in rows):
        continue
    evs = sorted({zh[vit[0][n]] for n in rows})
    if all(difflib.SequenceMatcher(None, a, b).ratio() >= MT_MIN_RATIO for a in evs for b in evs if a < b):
        keep += rows
keep.sort()
print(f"42t：翻譯後保留 {len(keep)}／{len(vit[2])} 筆（{len({vit_case[n] for n in keep})} 個 case）")
for n in keep[:3]:
    print("  ", labels[vit[2][n]], "｜", zh[vit[1][n]], "｜", zh[vit[0][n]][:80])
vit = ([zh[vit[0][n]] for n in keep], [zh[vit[1][n]] for n in keep], [vit[2][n] for n in keep])
'''
DATA_V, DATA_T = DATA_V.replace("__TRANS__", ""), DATA_V.replace("__TRANS__", TRANS)
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": ({"a": DATA_A, "b": DATA_B, "v": DATA_V, "t": DATA_T}[VARIANT]).strip("\n").splitlines(keepends=True)})


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old + f'LLM_RUNS.append(("{G}", "{RECIPE}", E_PREFIX, CLS_SEED, e_claims, e_contexts, e_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n')
    text = swap(text, '            assert SMOKE, f"{run_group} 組', f'            assert SMOKE or run_group == "{G}", ' + 'f"{run_group} 組')
    # soft targets (41a): only the CFEVER training call of the new group gets soft=SOFT_RN
    text = swap(text, "grad_accum=None, epochs=None):", "grad_accum=None, epochs=None, soft=False):")
    text = swap(text, "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)",
                "                loss = torch.nn.functional.cross_entropy(logits.float(), SOFT_RN_MATRIX.to(device)[batch_targets] if soft else batch_targets)")
    text = text.replace('run_recipe in ("H", "HN")', 'run_recipe in ("H", "HN", "HNS", "HNV")')
    text = swap(text, 'if run_recipe == "HN" and not (ckpt_dir', 'if run_recipe in ("HN", "HNS", "HNV") and not (ckpt_dir')
    # 42: the new group's warm-up set is OCNLI + VitaminC (W keeps OCNLI only)
    text = swap(text, """                    print(f"  OCNLI warm-up：{len(ocnli['train'][2])} 筆，{WARMUP_EPOCHS} epoch", flush=True)
                    model = train_llm(model, tok, encode_prompts(tok, ocnli["train"][1], ocnli["train"][0]), ocnli["train"][2],""",
                """                    warm_set = warm if run_recipe == "HNV" else ocnli["train"]
                    print(f"  warm-up：{len(warm_set[2])} 筆，{WARMUP_EPOCHS} epoch", flush=True)
                    model = train_llm(model, tok, encode_prompts(tok, warm_set[1], warm_set[0]), warm_set[2],""")
    text = swap(text, "model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir,",
                'model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir, soft=run_recipe == "HNS",')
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

METHOD = {"a": ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 J 組，CFEVER 的訓練在 REFUTES／NEI 之間用 soft target："
                 "refutes → (0, 0.85, 0.15)、NEI → (0, 0.15, 0.85)，supports 不變（AmbiFC, Glockner et al., TACL 2024；"
                 "fact-checking 資料約 16% 標錯或模稜兩可, arXiv 2506.13342）。"),
          "v": ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 V 組，warm-up 另加 3 萬筆 VitaminC（Schuster et al., NAACL 2021）"
                "真實 Wikipedia 修訂的對比樣本：同一個 case 的證據只差一個事實，標籤就不同；英文原文、三種標籤都保留。"),
          "t": ("與 42 相同，但 VitaminC 先用翻譯模型（Helsinki-NLP/opus-mt-en-zh，7,800 萬參數，不是 LLM）翻成中文、轉成繁體，"
                "只保留數字完整、句子完整、而且同一 case 的譯文仍幾乎相同的樣本。"),
          "b": ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 D 組，資料中最多 3,000 筆合成 NEI 換成「刪掉證據句中含有 claim 內容的一個子句」"
                "做出的 NEI（只用 SUPPORTS claim；Atanasova et al., *Fact Checking with Insufficient Evidence*, TACL 2022）。")}[VARIANT]
TITLE = {"a": "REFUTES／NEI soft target", "b": "刪掉部分證據句的 NEI", "v": "VitaminC 對比樣本 warm-up", "t": "翻成中文的 VitaminC warm-up"}[VARIANT]
WHY = {"a": "29e 的 NEI→REFUTES 錯誤中很多看起來是標註雜訊；硬標籤逼模型在這個邊界上過度自信。",
       "v": "OCNLI warm-up 是最後一個有效的改進；VitaminC 的對比樣本直接針對「只差一個事實」的 claim。",
       "t": "與 42 比較：warm-up 的語言與 CFEVER 相同是否有幫助。",
       "b": "原本的合成 NEI 是刪掉整句或整頁證據，模型學到「沒有證據＝NEI」；29e 有 72 題 NEI→SUPPORTS 是忽略了一個沒被證實的細節。"}[VARIANT]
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
