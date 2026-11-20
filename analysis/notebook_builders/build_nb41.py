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
  46b (group Z, 3 epochs): W exactly (data, seed, OCNLI warm-up, LoRA, learning rate), but the CFEVER training runs
      3 epochs instead of 2 (linear decay over the 3 epochs). Tests whether the LLM groups are under-trained.
  46e / 46f (groups O / C): W exactly, but the CFEVER training uses learning rate 1e-4 / 5e-5 instead of 2e-4
            (the OCNLI warm-up keeps 2e-4); they replace W in 29e's rule.
  46g (group I): W exactly, but LoRA rank 64 / alpha 128 instead of 16 / 32 (warm-up and CFEVER).
  46h (group Q): W exactly, but full fine-tuning (no LoRA; gradient checkpointing; lr 2e-5 for warm-up and CFEVER;
            no mid-training checkpoint because of disk space; final weights saved in bf16).
  46i (group G): W exactly, but the warm-up set is OCNLI (entailment / contradiction) + CHEF (Hu et al., NAACL 2022;
            real Chinese claims with gold evidence, train + dev, claims without evidence dropped, OpenCC to traditional).
  46j / 46k (groups E / T): W exactly, but 5% of the CFEVER training claims are held out as a validation set and the
            CFEVER training adapts to it: 46j early stopping (linear decay over at most 3 epochs, patience 3 checks),
            46k reduce-on-plateau (constant lr after warm-up, halved after 2 checks without improvement). Both keep the best checkpoint.
  46l (group J): 46j with three fixes for its noisy early stop (fixed in advance): stop on the mean of the last 3 validation
            losses, no stop and no restored checkpoint before epoch 1.5, patience 6 checks.
  46m (group U): W's data and recipe, but no separate warm-up: OCNLI (entailment / contradiction) is mixed into the CFEVER
            training data and both are trained together for 2 epochs (multi-task).
  46c / 46d (groups F / I, 3 epochs): Y / X exactly (x data, seed 2034 / 2030), but 3 CFEVER epochs; they replace Y / X
      on the 27b side of 29e's rule (W stays).
Fixed in advance: primary = 29e's rule (28o + swap detector) with the new group in place of W in 24e. Bar: current_best + 15.
Run from the project root:  python analysis/notebook_builders/build_nb41{a,b}.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = globals().get("VARIANT", "a")         # "a" = 41a (soft R/N targets), "b" = 41b (clause-deletion NEI), "v" = 42 (VitaminC)
TAG, G = {"a": "41a", "b": "41b", "v": "42", "t": "42t", "e": "46b", "y": "46c", "x": "46d", "l": "46e", "m": "46f", "r": "46g", "f": "46h", "c": "46i", "j": "46j", "k": "46k", "s": "46l", "o": "46m"}[VARIANT], {"a": "J", "b": "D", "v": "V", "t": "U", "e": "Z", "y": "F", "x": "I", "l": "O", "m": "C", "r": "I", "f": "Q", "c": "G", "j": "E", "k": "T", "s": "J", "o": "U"}[VARIANT]
RECIPE = {"a": "HNS", "b": "HN", "v": "HNV", "t": "HNV", "e": "HN3", "y": "HN3", "x": "HN3", "l": "HNL", "m": "HNL", "r": "HNR", "f": "HNF", "c": "HNC", "j": "HNE", "k": "HNP", "s": "HNE", "o": "HNM"}[VARIANT]
REPL = {"y": "Y", "x": "X"}.get(VARIANT, "W")              # the group the new one replaces in 29e's rule
SEED_VAR = "P_SEED" if REPL == "Y" else "CLS_SEED"        # W and X use seed 2030, Y 2034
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
DATA_E = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46b：與 W 組完全相同（資料、seed、OCNLI warm-up、LoRA、learning rate），只把 CFEVER 的訓練從 2 epoch 改成 3 epoch。
E3_EPOCHS = 3   # 事先固定
RECIPE_FP["HN3"] = RECIPE_FP["HN"] + ("CFEVER epochs", E3_EPOCHS)
e_claims, e_contexts, e_targets = __SRC__   # 與被取代的組相同的資料（smoke 時已抽樣）
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())}, "｜CFEVER epoch：", E3_EPOCHS)
"""
DATA_L = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46e／46f：與 W 組完全相同（資料、seed、OCNLI warm-up、LoRA、2 epoch），只把 CFEVER 訓練的 learning rate 從 2e-4 改成 __LR__。
E_LR = __LR__   # 事先固定；OCNLI warm-up 仍用 2e-4
RECIPE_FP["HNL"] = RECIPE_FP["HN"] + ("CFEVER learning rate", E_LR)
e_claims, e_contexts, e_targets = nei_claims, nei_contexts, nei_targets   # 與 W 相同的資料（smoke 時已抽樣）
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())}, "｜CFEVER learning rate：", E_LR)
""".replace("__LR__", {"l": "1e-4", "m": "5e-5"}.get(VARIANT, "None"))
DATA_G = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46g／46h：與 W 組完全相同（資料、seed、OCNLI warm-up、2 epoch），只改訓練的參數化方式（事先固定）。
E_LORA = (64, 128)   # 46g：LoRA rank／alpha（W：16／32）
FT_LR = 2e-5         # 46h：full fine-tuning 的 learning rate（warm-up 與 CFEVER 都用；LoRA 的 2e-4 對全參數太大）
RECIPE_FP["HNR"] = RECIPE_FP["HN"] + ("LoRA rank/alpha", E_LORA)
RECIPE_FP["HNF"] = RECIPE_FP["HN"] + ("full fine-tuning", FT_LR, "gradient checkpointing", "no mid-training checkpoint")
e_claims, e_contexts, e_targets = nei_claims, nei_contexts, nei_targets   # 與 W 相同的資料（smoke 時已抽樣）
print("新組訓練筆數：", len(e_claims), {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())}, "｜", __WHAT__)
""".replace("__WHAT__", '"LoRA rank／alpha", E_LORA' if VARIANT == "r" else '"full fine-tuning, lr", FT_LR')
DATA_C = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46i：CHEF（Hu et al., *CHEF: A Pilot Chinese Dataset for Evidence-Based Fact-Checking*, NAACL 2022）加入 warm-up。
# 真實的中文 claim（6 個事實查核網站，政治、衛生等），每題有人工標註的 gold evidence（最多 5 句），標籤＝supported／refuted／NEI。
# 事先固定：用 train＋dev（不用 CHEF 的 test）；沒有任何 gold evidence 的題目全部去掉（S／R 沒有證據無法判斷；
# NEI 沒有證據會強化「沒有證據＝NEI」，與 W 去掉 OCNLI neutral 的理由相同）；證據句依順序串接；不用文章標題（常直接寫出結論）；
# 簡體 → 繁體（OpenCC）。標籤 0／1／2 ＝ supported／refuted／NEI（與 CFEVER 的順序相同）。
import tarfile
CHEF_URL = "https://drive.usercontent.google.com/download?id=1QKe9i-yXDKh87p4ukRFSnzE03-hAzMto&export=download&confirm=t"   # 作者 README 的 Google Drive 連結
def load_chef():
    folder = OUTPUT_DIR / "data" / "chef"
    if not (folder / "CHEF" / "train.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        import io, requests
        response = requests.get(CHEF_URL, timeout=600)
        response.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
            archive.extractall(folder, members=[m for m in archive.getmembers() if m.isfile() and m.name.endswith(".json")], filter="data")
        print("已下載 CHEF：", CHEF_URL, "→", folder)
    contexts, claims, targets = [], [], []
    for split in ("train", "dev"):
        for r in json.loads((folder / "CHEF" / f"{split}.json").read_text(encoding="utf-8")):
            gold = r["gold evidence"]
            sentences = [v["text"].strip() for _, v in sorted(gold.items(), key=lambda kv: int(kv[0])) if v["text"].strip()]
            if not sentences:
                continue
            contexts.append(to_traditional(" ".join(sentences))); claims.append(to_traditional(r["claim"].strip())); targets.append(int(r["label"]))
    return contexts, claims, targets
chef = load_chef()
assert set(chef[2]) == {0, 1, 2} and labels[0].upper() == "SUPPORTS" and labels[1].upper() == "REFUTES"
warm = tuple(list(a) + list(b) for a, b in zip(ocnli["train"], chef))
order = list(range(len(warm[2])))
random.Random(SEED + 44).shuffle(order)
warm = tuple([column[j] for j in order] for column in warm)
if TRAIN_LIMIT:
    warm = tuple(column[:TRAIN_LIMIT] for column in warm)
RECIPE_FP["HNC"] = RECIPE_FP["HN"] + ("CHEF warm-up", CHEF_URL, fingerprint(chef))
e_claims, e_contexts, e_targets = nei_claims, nei_contexts, nei_targets   # 與 W 組相同的 CFEVER 資料（smoke 時已抽樣）
print("CHEF：", len(chef[2]), {labels[k]: v for k, v in sorted(collections.Counter(chef[2]).items())},
      "｜warm-up 合計：", len(warm[2]), {labels[k]: v for k, v in sorted(collections.Counter(warm[2]).items())})
print("範例：證據＝", chef[0][0][:120], "／敘述＝", chef[1][0], "→", labels[chef[2][0]])
"""
DATA_D = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46j／46k：與 W 組相同（資料、seed、OCNLI warm-up、LoRA、learning rate 2e-4），但 CFEVER 的訓練依驗證集動態調整（事先固定）：
# 從 W 的訓練資料中，依 claim 文字留出 5% 的 claim（連同由它產生的所有列）當驗證集；不用 CFEVER dev（dev 是唯一的評分，不能拿來選）。
# 每 250 次參數更新算一次驗證集的 cross-entropy，保留最好的 checkpoint。
#  46j（early）：warm-up 與 W 相同，之後 linear decay 到最多 3 epoch；連續 3 次沒有進步就停止。
#  46k（plateau）：warm-up 與 W 相同，之後 learning rate 固定；連續 2 次沒有進步就減半，最多減半 3 次，之後再停滯就停止；最多 3 epoch。
DYN_MODE = "__MODE__"
DYN_HOLDOUT, DYN_EVAL_EVERY, DYN_MAX_EPOCHS = 0.05, 250, 3
DYN_PATIENCE, DYN_PLATEAU_PATIENCE, DYN_FACTOR, DYN_MAX_REDUCTIONS = 3, 2, 0.5, 3
DYN_SMOOTH, DYN_MIN_EPOCHS = 1, 0.0   # 46j／46k：不平滑、沒有最短長度
__FIX__if SMOKE:
    DYN_EVAL_EVERY = 3   # smoke 只有約 15 次更新：讓驗證、停止、減半的邏輯都實際跑到
_claims = sorted(set(nei_claims))
_held = set(random.Random(SEED + 45).sample(_claims, max(1, round(DYN_HOLDOUT * len(_claims)))))
_rows = [n for n, c in enumerate(nei_claims) if c not in _held]
_vrows = [n for n, c in enumerate(nei_claims) if c in _held]
e_claims, e_contexts, e_targets = ([column[n] for n in _rows] for column in (nei_claims, nei_contexts, nei_targets))
val_set = tuple([column[n] for n in _vrows] for column in (nei_claims, nei_contexts, nei_targets))
RECIPE_FP["HNE" if DYN_MODE == "early" else "HNP"] = RECIPE_FP["HN"] + ("dynamic", DYN_MODE, DYN_HOLDOUT, DYN_EVAL_EVERY, DYN_MAX_EPOCHS, DYN_PATIENCE,
                                                                     DYN_PLATEAU_PATIENCE, DYN_FACTOR, DYN_MAX_REDUCTIONS, fingerprint(sorted(_held)))
if DYN_SMOOTH > 1 or DYN_MIN_EPOCHS:
    RECIPE_FP["HNE" if DYN_MODE == "early" else "HNP"] += ("smoothed", DYN_SMOOTH, "min epochs", DYN_MIN_EPOCHS)
print("動態訓練：", DYN_MODE, "｜訓練", len(e_targets), "列；驗證", len(val_set[2]), "列（", len(_held), "個 claim）",
      {labels[k]: v for k, v in sorted(collections.Counter(val_set[2]).items())})

def train_llm_dyn(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None, soft=False, epochs=None):
    # 與 train_llm 相同的前向／反向；另外每 DYN_EVAL_EVERY 次更新在驗證集上評估，依 DYN_MODE 調整，最後還原最好的 adapter。
    # 不存中途 checkpoint（中斷後重新訓練這個模型）。
    bs, ga = LLM_BATCH_SIZE, LLM_GRAD_ACCUM
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(encoded) / bs)
    updates_per_epoch = math.ceil(batches_per_epoch / ga)
    warmup = int(0.1 * LLM_EPOCHS * updates_per_epoch)   # 與 W 相同長度的 warm-up
    if DYN_MODE == "early":
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, DYN_MAX_EPOCHS * updates_per_epoch)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: min(1.0, (u + 1) / max(1, warmup)))
    val_encoded, val_targets = encode_prompts(tok, val_set[0], val_set[1]), torch.tensor(val_set[2])
    def validate():
        probs = predict_llm(model, tok, val_encoded, answer_ids)
        model.train()
        return (torch.nn.functional.nll_loss(probs.clamp_min(1e-9).log(), val_targets).item(),
                (probs.argmax(1) == val_targets).float().mean().item())
    best_loss, best_state, best_at, bad, reductions, updates, history, stop = float("inf"), None, 0, 0, 0, 0, [], False
    losses = []   # 每次驗證的 loss；比較的是最近 DYN_SMOOTH 次的平均
    order = list(range(len(encoded)))
    rng = random.Random(seed)
    for epoch in range(DYN_MAX_EPOCHS):
        model.train()
        rng.shuffle(order)
        optimizer.zero_grad()
        total_loss = 0.0
        for step, start in enumerate(range(0, len(order), bs), start=1):
            batch_ids = order[start:start + bs]
            input_ids, attention = collate([encoded[i] for i in batch_ids], tok.pad_token_id)
            batch_targets = torch.tensor([targets[i] for i in batch_ids], device=device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                logits = answer_logits(model, input_ids, attention, answer_ids)
            loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)
            (loss / ga).backward()
            total_loss += loss.item()
            if step % ga and step != batches_per_epoch:
                continue
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step(); optimizer.zero_grad(); scheduler.step()
            updates += 1
            if updates % DYN_EVAL_EVERY:
                continue
            val_loss, val_acc = validate()
            history.append({"update": updates, "epoch": round(updates / updates_per_epoch, 3), "lr": optimizer.param_groups[0]["lr"],
                            "train_loss": total_loss / step, "val_loss": val_loss, "val_acc": val_acc})
            print(f"  update {updates}（epoch {updates / updates_per_epoch:.2f}）lr {optimizer.param_groups[0]['lr']:.2e}："
                  f"train {total_loss / step:.4f}｜val loss {val_loss:.4f}、acc {val_acc:.4f}", flush=True)
            losses.append(val_loss)
            metric = sum(losses[-DYN_SMOOTH:]) / len(losses[-DYN_SMOOTH:])
            if updates < DYN_MIN_EPOCHS * updates_per_epoch:   # 最短訓練長度之前：不停止，也不保留 checkpoint
                continue
            if metric < best_loss - 1e-4:
                best_loss, best_at, bad = metric, updates, 0
                best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                continue
            bad += 1
            if DYN_MODE == "early" and bad >= DYN_PATIENCE:
                stop = True
            elif DYN_MODE == "plateau" and bad >= DYN_PLATEAU_PATIENCE:
                if reductions >= DYN_MAX_REDUCTIONS:
                    stop = True
                else:
                    reductions, bad = reductions + 1, 0
                    scheduler.base_lrs = [b * DYN_FACTOR for b in scheduler.base_lrs]
                    for group in optimizer.param_groups:
                        group["lr"] *= DYN_FACTOR
                    print(f"  learning rate 減半（第 {reductions} 次）", flush=True)
            if stop:
                break
        if stop:
            break
    val_loss, val_acc = validate()   # 訓練結束時的狀態也列入比較
    history.append({"update": updates, "epoch": round(updates / updates_per_epoch, 3), "lr": optimizer.param_groups[0]["lr"],
                    "train_loss": None, "val_loss": val_loss, "val_acc": val_acc, "final": True})
    losses.append(val_loss)
    metric = sum(losses[-DYN_SMOOTH:]) / len(losses[-DYN_SMOOTH:])
    if metric < best_loss - 1e-4 or best_state is None:
        best_loss, best_at = metric, updates
        best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    set_peft_model_state_dict(model, best_state)
    print(f"  {'提早停止' if stop else '跑完'}：共 {updates} 次更新（{updates / updates_per_epoch:.2f} epoch）；"
          f"還原 update {best_at}（epoch {best_at / updates_per_epoch:.2f}）的 adapter，val loss {best_loss:.4f}", flush=True)
    out = OUTPUT_DIR / "cache" / "dyn_history"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{EXPERIMENT_TAG}_{tok.name_or_path.split('/')[-1]}.json").write_text(
        json.dumps({"best_update": best_at, "updates_per_epoch": updates_per_epoch, "stopped_early": stop, "history": history}, indent=1), encoding="utf-8")
    return model
""".replace("__MODE__", "plateau" if VARIANT == "k" else "early").replace("__FIX__", (
    "DYN_SMOOTH, DYN_MIN_EPOCHS, DYN_PATIENCE = 3, 1.5, 6   # 46l：修正 46j 太早停止（事先固定）\n" if VARIANT == "s" else ""))
DATA_M = r"""
# Written with help from Claude (Anthropic), a generative AI assistant.
# 46m：OCNLI 不再先 warm-up，而是混入 CFEVER 的訓練資料一起訓練 2 epoch（multi-task；事先固定）。
# OCNLI 只用 entailment／contradiction（與 W 的 warm-up 相同的 33,255 筆）；CFEVER 資料與 W 相同；沒有另外的 warm-up 階段。
_nli = ocnli["train"] if not TRAIN_LIMIT else tuple(column[:TRAIN_LIMIT] for column in ocnli["train"])
e_claims = list(nei_claims) + list(_nli[1])
e_contexts = list(nei_contexts) + list(_nli[0])
e_targets = list(nei_targets) + list(_nli[2])
RECIPE_FP["HNM"] = RECIPE_FP["H"] + ("OCNLI entailment/contradiction mixed into the CFEVER training", fingerprint(ocnli["train"]))
print("multi-task 訓練筆數：CFEVER", len(nei_targets), "＋OCNLI", len(_nli[2]), "＝", len(e_targets),
      {labels[k]: v for k, v in sorted(collections.Counter(e_targets).items())})
"""
DATA_E = DATA_E.replace("__SRC__", "nei_claims, nei_contexts, nei_targets" if REPL == "W" else "x_claims, x_contexts, x_targets")
cells.insert(i + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": ({"a": DATA_A, "b": DATA_B, "v": DATA_V, "t": DATA_T, "e": DATA_E, "y": DATA_E, "x": DATA_E, "l": DATA_L, "m": DATA_L, "r": DATA_G, "f": DATA_G, "c": DATA_C, "j": DATA_D, "k": DATA_D, "s": DATA_D, "o": DATA_M}[VARIANT]).strip("\n").splitlines(keepends=True)})


def runs(text):
    old = 'LLM_RUNS.append(("Y", "HN", Y_PREFIX, P_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n'
    text = swap(text, old, old + f'LLM_RUNS.append(("{G}", "{RECIPE}", E_PREFIX, {SEED_VAR}, e_claims, e_contexts, e_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次\n')
    text = swap(text, '            assert SMOKE, f"{run_group} 組', f'            assert SMOKE or run_group == "{G}", ' + 'f"{run_group} 組')
    # soft targets (41a): only the CFEVER training call of the new group gets soft=SOFT_RN
    text = swap(text, "grad_accum=None, epochs=None):", "grad_accum=None, epochs=None, soft=False):")
    text = swap(text, "                loss = torch.nn.functional.cross_entropy(logits.float(), batch_targets)",
                "                loss = torch.nn.functional.cross_entropy(logits.float(), SOFT_RN_MATRIX.to(device)[batch_targets] if soft else batch_targets)")
    text = text.replace('run_recipe in ("H", "HN")', 'run_recipe in ("H", "HN", "HNS", "HNV", "HN3", "HNL", "HNR", "HNF", "HNC", "HNE", "HNP", "HNM")')
    text = swap(text, 'if run_recipe == "HN" and not (ckpt_dir', 'if run_recipe in ("HN", "HNS", "HNV", "HN3", "HNL", "HNR", "HNF", "HNC", "HNE", "HNP") and not (ckpt_dir')
    # 42: the new group's warm-up set is OCNLI + VitaminC (W keeps OCNLI only)
    text = swap(text, """                    print(f"  OCNLI warm-up：{len(ocnli['train'][2])} 筆，{WARMUP_EPOCHS} epoch", flush=True)
                    model = train_llm(model, tok, encode_prompts(tok, ocnli["train"][1], ocnli["train"][0]), ocnli["train"][2],""",
                """                    warm_set = warm if run_recipe in ("HNV", "HNC") else ocnli["train"]
                    print(f"  warm-up：{len(warm_set[2])} 筆，{WARMUP_EPOCHS} epoch", flush=True)
                    model = train_llm(model, tok, encode_prompts(tok, warm_set[1], warm_set[0]), warm_set[2],""")
    text = swap(text, "model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir,",
                'model = (train_llm_dyn if run_recipe in ("HNE", "HNP") else train_llm)(model, tok, train_encoded, run_targets, answer_ids, E_LR if run_recipe == "HNL" else FT_LR if run_recipe == "HNF" else learning_rate, run_seed, None if run_recipe == "HNF" else ckpt_dir, soft=run_recipe == "HNS", epochs=E3_EPOCHS if run_recipe == "HN3" else None,')
    text = swap(text, """            trained = (adapter_dir / "adapter_config.json").exists()
            if trained:""", """            trained = (adapter_dir / ("full_model_bf16.pt" if run_recipe == "HNF" else "adapter_config.json")).exists()
            if run_recipe == "HNF":   # 46h：full fine-tuning（不用 LoRA）
                model.config.use_cache = False
                model.gradient_checkpointing_enable()
                if trained:
                    model.load_state_dict({k: v.float() for k, v in torch.load(adapter_dir / "full_model_bf16.pt", map_location="cpu").items()})
                    print("  載入已訓練完成的模型（跳過訓練）：", adapter_dir, flush=True)
            elif trained:""")
    text = swap(text, "model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA,",
                'model = get_peft_model(model, LoraConfig(r=E_LORA[0] if run_recipe == "HNR" else LORA_RANK, lora_alpha=E_LORA[1] if run_recipe == "HNR" else LORA_ALPHA,')
    text = swap(text, "answer_ids, learning_rate, run_seed, None, epochs=WARMUP_EPOCHS)",
                'answer_ids, FT_LR if run_recipe == "HNF" else learning_rate, run_seed, None, epochs=WARMUP_EPOCHS)')
    text = swap(text, "                model.save_pretrained(adapter_dir)   # 存下 LoRA adapter\n",
                "                if run_recipe == \"HNF\":   # 全參數：只存 bf16 權重（約 1.6 GB）\n"
                "                    adapter_dir.mkdir(parents=True, exist_ok=True)\n"
                "                    torch.save({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, adapter_dir / \"full_model_bf16.pt\")\n"
                "                else:\n"
                "                    model.save_pretrained(adapter_dir)   # 存下 LoRA adapter\n")
    return text


edit("LLM_RUNS = [", runs)


def evaluate(text):
    text = swap(text, 'PRIMARY = f"submission 29e（本次，29d＋逐組排除同義改寫）"',
                'SUB29E = "submission 29e（28o＋逐組替換偵測）"\n' +
                (('SUB24E3, SUB28O3 = f"24e‴（{ENCODER}＋L＋M＋{V}＋P＋__G__）", "28o‴（24e‴；24e‴ 判 NEI 而 27b 不是時用 27b）"\n'
                  if REPL == "W" else
                  'SUB24E3, SUB28O3 = f"27b‴（{ENCODER}＋L＋M＋__XY__）", "28o‴（24e；24e 判 NEI 而 27b‴ 不是時用 27b‴）"\n')
                 .replace("__G__", G).replace("__XY__", "＋".join("XY".replace(REPL, G)))) +
                f'PRIMARY = "submission {TAG}（本次，29e 的規則、{"24e" if REPL == "W" else "27b"} 的 {REPL} 換成 {G}）"')
    text = swap(text, 'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", PRIMARY: "SWAPB"}',
                'SUB27B: ENCODER + "LMXY", SUB28O: "OVR", SUB29E: "SWAP29E",\n' +
                (f'        SUB24E3: ENCODER + "LM" + V + "P{G}", ' if REPL == "W" else f'        SUB24E3: ENCODER + "LM{"XY".replace(REPL, G)}", ') +
                f'SUB28O3: "OVR3", PRIMARY: "SWAPB", "{REPL} 單獨": "{REPL}", "{G} 單獨": "{G}"' + '}')
    text = swap(text, '''def group_mean(groups, split):
    if groups != "OVR":
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "PW", split).clone()''', '''def group_mean(groups, split):
    if groups not in ("OVR", "OVR3"):
        return _plain_group_mean(groups, split)
    p24 = _plain_group_mean(ENCODER + "LM" + V + "P" + ("W" if groups == "OVR" else "__W__"), split).clone()
    p27b = _plain_group_mean(ENCODER + "LM" + ("XY" if groups == "OVR" else "__XY__"), split)'''.replace("__W__", G if REPL == "W" else "W")
                .replace("__XY__", "XY".replace(REPL, G)))
    text = swap(text, '''    p27b = _plain_group_mean(ENCODER + "LM" + ("XY" if groups == "OVR" else "%s"), split)
    p27b = _plain_group_mean(ENCODER + "LMXY", split)''' % "XY".replace(REPL, G),
                '''    p27b = _plain_group_mean(ENCODER + "LM" + ("XY" if groups == "OVR" else "%s"), split)''' % "XY".replace(REPL, G))
    text = swap(text, 'def group_mean_swapb(split):\n    p = group_mean("OVR", split).clone()',
                'def group_mean_swapb(split, base="OVR3"):\n    p = group_mean(base, split).clone()')
    text = swap(text, '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n',
                '    if groups == "SWAPB":\n        return group_mean_swapb(split)\n'
                '    if groups == "SWAP29E":\n        return group_mean_swapb(split, "OVR")\n')
    text = swap(text, 'for g in ("W", "K", "X", "Y"):', f'for g in ("{REPL}", "{G}"):')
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
          "e": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、LoRA 與 learning rate 不變）的 Z 組，"
                "只把 CFEVER 的訓練從 2 epoch 改成 3 epoch（linear decay 拉長到 3 epoch）。"),
          "l": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、LoRA、2 epoch）的 O 組，"
                "只把 CFEVER 訓練的 learning rate 從 2e-4 降到 1e-4（OCNLI warm-up 仍用 2e-4）。"),
          "m": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、LoRA、2 epoch）的 C 組，"
                "只把 CFEVER 訓練的 learning rate 從 2e-4 降到 5e-5（OCNLI warm-up 仍用 2e-4）。"),
          "r": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、learning rate、2 epoch）的 I 組，"
                "只把 LoRA 的 rank／alpha 從 16／32 加大到 64／128。"),
          "f": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、2 epoch）的 Q 組，不用 LoRA 而是 full fine-tuning"
                "（全部參數，gradient checkpointing，learning rate 2e-5）。"),
          "c": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、LoRA、2 epoch）的 G 組，warm-up 另加 CHEF"
                "（Hu et al., NAACL 2022）的真實中文事實查核 claim 與人工標註的證據（train＋dev，去掉沒有證據的題目，轉繁體，三種標籤都保留）。"),
          "j": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、LoRA、learning rate 2e-4）的 E 組，留出 5% 的訓練 claim 當驗證集，"
                "CFEVER 的訓練用 early stopping（最多 3 epoch，連續 3 次驗證沒有進步就停），保留驗證 loss 最好的 checkpoint。"),
          "k": ("W 組完全相同（24e：H＋OCNLI warm-up、N 組資料、seed 2030、LoRA、learning rate 2e-4）的 T 組，留出 5% 的訓練 claim 當驗證集，"
                "CFEVER 的訓練用 reduce-on-plateau（warm-up 後 learning rate 固定，驗證停滯就減半），保留驗證 loss 最好的 checkpoint。"),
          "s": ("與 46j 相同（W 組＋5% 驗證集＋early stopping）的 J 組，修正 46j 因驗證 loss 雜訊而太早停止的問題："
                "用最近 3 次驗證 loss 的平均判斷、epoch 1.5 之前不停止也不保留 checkpoint、patience 6 次。"),
          "o": ("W 組的資料與方式（24e：H、N 組資料、seed 2030、LoRA、2 epoch）的 U 組，但 OCNLI（entailment／contradiction）不先 warm-up，"
                "而是混入 CFEVER 的訓練資料一起訓練（multi-task）。"),
          "y": ("Y 組完全相同（27b：H＋OCNLI warm-up、X／Y 組資料、seed 2034）的 F 組，只把 CFEVER 的訓練從 2 epoch 改成 3 epoch；取代 27b 中的 Y。"),
          "x": ("X 組完全相同（27b：H＋OCNLI warm-up、X／Y 組資料、seed 2030）的 I 組，只把 CFEVER 的訓練從 2 epoch 改成 3 epoch；取代 27b 中的 X。"),
          "b": ("W 方式（24e：H＋OCNLI warm-up、N 組資料、seed 2030）的 D 組，資料中最多 3,000 筆合成 NEI 換成「刪掉證據句中含有 claim 內容的一個子句」"
                "做出的 NEI（只用 SUPPORTS claim；Atanasova et al., *Fact Checking with Insufficient Evidence*, TACL 2022）。")}[VARIANT]
TITLE = {"a": "REFUTES／NEI soft target", "b": "刪掉部分證據句的 NEI", "v": "VitaminC 對比樣本 warm-up", "t": "翻成中文的 VitaminC warm-up", "e": "訓練 3 epoch", "y": "Y 組訓練 3 epoch", "x": "X 組訓練 3 epoch", "l": "learning rate 1e-4", "m": "learning rate 5e-5", "r": "LoRA rank 64", "f": "full fine-tuning", "c": "CHEF warm-up", "j": "early stopping", "k": "reduce-on-plateau", "s": "修正後的 early stopping", "o": "OCNLI multi-task"}[VARIANT]
WHY = {"a": "29e 的 NEI→REFUTES 錯誤中很多看起來是標註雜訊；硬標籤逼模型在這個邊界上過度自信。",
       "v": "OCNLI warm-up 是最後一個有效的改進；VitaminC 的對比樣本直接針對「只差一個事實」的 claim。",
       "t": "與 42 比較：warm-up 的語言與 CFEVER 相同是否有幫助。",
       "e": "檢查 LLM 組是否訓練不足：若 Z 組單獨明顯優於 W（2305），再考慮把其他組也改成 3 epoch。",
       "l": "46b／46c 的 3 epoch 讓單組下降 21–29（過擬合）；檢查較小的 learning rate 是否讓 W 組更好。",
       "m": "與 46e 一起看 learning rate 的趨勢：若 5e-5 比 1e-4 更好，表示 2e-4 明顯太大。",
       "r": "learning rate 與 epoch 都已調好；檢查 LoRA 的容量是否限制了 LLM 組。",
       "f": "submission 20 原本計畫 full fine-tuning，但當時記憶體不足；43b 的 gradient checkpointing 讓它可行。",
       "c": "OCNLI warm-up 是唯一有效的 warm-up；CHEF 與 CFEVER 是同一個任務（中文 claim＋證據 → 三類），比 OCNLI、VitaminC 更接近。",
       "j": "3 epoch 變差、較小的 learning rate 沒有差別；依驗證集決定何時停止，看最佳點是否不在 2 epoch 結束時。",
       "k": "與 46j 一起看：依驗證集調整 learning rate，而不是固定的 linear decay。",
       "s": "46j 在 epoch 0.76 就停止（訓練不足）；檢查修正後的 early stopping 是否勝過固定的 2 epoch。",
       "o": "先 warm-up 再訓練 CFEVER，NLI 的能力可能在 CFEVER 訓練中被覆蓋；一起訓練可以保留。",
       "y": "與 46b 相同的檢查，用在 27b 那一側的 Y 組。", "x": "與 46b 相同的檢查，用在 27b 那一側的 X 組。",
       "b": "原本的合成 NEI 是刪掉整句或整頁證據，模型學到「沒有證據＝NEI」；29e 有 72 題 NEI→SUPPORTS 是忽略了一個沒被證實的細節。"}[VARIANT]
cells[0]["source"] = f"""# CFEVER：Submission {TAG} — {TITLE}

本次：{METHOD}{WHY}

**事先固定**：主要結果＝29e 的規則（28o＋逐組替換偵測），{"24e" if REPL == "W" else "27b"} 中的 {REPL} 換成 {G}。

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
