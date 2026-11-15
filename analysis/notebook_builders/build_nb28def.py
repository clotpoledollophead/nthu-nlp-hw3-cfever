# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build submissions 28d / 28e / 28f: more REFUTES-vs-NEI specialists, each through 28b's predeclared gate and mix on 24e.

All three score each of the 5 evidence sentences separately against the claim and take the highest P(contradiction):
  28d  IDEA-CCNL/Erlangshen-Roberta-330M-NLI FINE-TUNED on CFEVER sentence pairs (real claims only, no synthetic data):
       (gold proof sentence, REFUTES claim) -> contradiction; (gold proof sentence, SUPPORTS claim) -> entailment;
       (non-proof top-ranked sentence, any claim; up to 2 per claim, 5 for NEI claims) -> neutral.
       1 epoch, lr 1e-5, batch 16, 256 tokens, seed 2030.
  28e  MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (multilingual NLI, 279M), zero-shot.
  28f  zero-shot average of 28c's Erlangshen-NLI and 28e's mDeBERTa (both caches reused).
Gate/mix (unchanged from 28b): base = 24e; on dev claims whose 24e top-2 are REFUTES/NEI and gold is REFUTES or NEI, the score
must have a higher AUC than 24e's REFUTES share; if so that pair's REFUTES share = 0.5 x 24e + 0.5 x score, else = 24e.
Run from the project root:  python analysis/notebook_builders/build_nb28def.py --variant d|e|f [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

VARIANT = sys.argv[sys.argv.index("--variant") + 1]
assert VARIANT in ("d", "e", "f")
TAG = f"28{VARIANT}"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(f"NLP_HW3_NTHU_115065538_submission{TAG}.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28c.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28c.py", "--force", "--out", str(path)], check=True,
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


ERL = "IDEA-CCNL/Erlangshen-Roberta-330M-NLI"
MDB = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
MODELS = {"d": [ERL], "e": [MDB], "f": [ERL, MDB]}[VARIANT]
# zero-shot caches are keyed by model, so 28f reuses 28c's (prefix sub28cZ) and 28e's (prefix sub28eZ) scores
PREFIXES = {"d": {ERL: "sub28dT"}, "e": {MDB: "sub28eZ"}, "f": {ERL: "sub28cZ", MDB: "sub28eZ"}}[VARIANT]

param = code_with('EXPERIMENT_TAG = "submission-28c"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28c"', f'EXPERIMENT_TAG = "submission-{TAG}"')
text = swap(text, 'SPEC_PREFIX = "sub28cZ"            # refutes／NEI 專家（本次）：零樣本、逐句的 NLI\n'
                  'NLI_MODEL, NLI_CONTRADICTION = "IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 0   # 標籤：0 矛盾／1 中立／2 蘊含\n',
            f'NLI_MODELS = {MODELS!r}   # refutes／NEI 專家（本次）\n'
            f'NLI_PREFIXES = {PREFIXES!r}\n'
            f'FINETUNE_SENTENCES = {VARIANT == "d"}   # 28d：在 CFEVER 的句對上微調（1 epoch、lr 1e-5、batch 16）\n')
text = swap(text, 'SMOKE = os.environ.get("SUB28C_SMOKE") == "1"', f'SMOKE = os.environ.get("SUB{TAG.upper()}_SMOKE") == "1"')
text = swap(text, '    SPEC_PREFIX = "sub28csmokeZ"',
            f'    NLI_PREFIXES = {{m: "sub{TAG}smoke" + p[-1] for m, p in NLI_PREFIXES.items()}}')
text = text.replace('"submission-28c-smoke", "sub28csmokeN", "sub28csmokeP", "sub28csmokeW", "sub28csmokeK", "sub28csmokeX", "sub28csmokeY"',
                    f'"submission-{TAG}-smoke", "sub{TAG}smokeN", "sub{TAG}smokeP", "sub{TAG}smokeW", "sub{TAG}smokeK", "sub{TAG}smokeX", "sub{TAG}smokeY"')
cells[param]["source"] = text.splitlines(keepends=True)

SPEC_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# refutes／NEI 專家（逐句）：每個 NLI 模型對 5 句證據逐句讀（頁面標題：句子, claim），取最高的 P(矛盾)；多個模型取平均。
# FINETUNE_SENTENCES（28d）：先在 CFEVER 的真實 claim 句對上微調（證明句＋refutes claim → 矛盾；證明句＋supports claim → 蘊含；
# 其他排名靠前的句子 → 中立），不使用任何合成資料。結果依 fingerprint 存成快取。
from transformers import AutoModelForSequenceClassification
R_ID, N_ID = label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]
SPEC_SPLITS = {"dev": (list(dev_df["claim"]), dev_evidence_20c), "test": (list(test_df["claim"]), test_evidence_20c)}

def premise(page, sid):
    sentence = page_sentences.get(page, {}).get(sid)
    return base_title(page) + "：" + sentence if sentence else None

def nli_index(model, name):
    hits = [i for i, l in model.config.id2label.items() if l.lower().startswith(name)]
    assert len(hits) == 1, model.config.id2label
    return int(hits[0])

def sentence_pairs():
    """28d 的訓練句對（只用真實 claim）：(前提, claim, NLI 標籤名)。"""
    rng, pairs = random.Random(CLS_SEED), []
    for i, row in enumerate(train_df.itertuples()):
        label = row.label.upper()
        gold = find_gold_group(row) if label != "NOT ENOUGH INFO" else None
        gold_keys = {(item[2], item[3]) for item in gold} if gold else set()
        for key in sorted(gold_keys):
            p = premise(*key)
            if p:
                pairs.append((p, row.claim, "contradiction" if label == "REFUTES" else "entailment"))
        others = [tuple(e) for e in train_ranked[i] if tuple(e) not in gold_keys][:EVIDENCE_TOP_K]
        for key in (others if label == "NOT ENOUGH INFO" else others[:2]):
            p = premise(*key)
            if p:
                pairs.append((p, row.claim, "neutral"))
    rng.shuffle(pairs)
    return pairs[:TRAIN_LIMIT] if TRAIN_LIMIT else pairs

def finetune(model, tok, pairs):
    targets = torch.tensor([nli_index(model, name) for _, _, name in pairs])
    steps = math.ceil(len(pairs) / 16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=USE_AMP and AMP_DTYPE == torch.float16)
    torch.manual_seed(CLS_SEED)
    model.train()
    for k, s in enumerate(range(0, len(pairs), 16), 1):
        batch = pairs[s:s + 16]
        enc = tok([a for a, _, _ in batch], [b for _, b, _ in batch], truncation="only_first", max_length=SPEC_MAX_LEN,
                  padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
            logits = model(**enc).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), targets[s:s + 16].to(device))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if k % 500 == 0:
            print(f"    step {k}/{steps}  loss {loss.item():.4f}", flush=True)
    model.eval()
    return model

def max_contradiction(claims, evidence_lists, tok, model):
    contra_id = nli_index(model, "contra")
    pairs, owner = [], []
    for i, (claim, evidence) in enumerate(zip(claims, evidence_lists)):
        for key in [tuple(e) for e in evidence[:EVIDENCE_TOP_K]]:
            p = premise(*key)
            if p:
                pairs.append((p, claim))
                owner.append(i)
    contra = torch.zeros(len(pairs))
    with torch.no_grad():
        for s in range(0, len(pairs), 64):
            batch = pairs[s:s + 64]
            enc = tok([a for a, _ in batch], [b for _, b in batch], truncation="only_first", max_length=SPEC_MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                contra[s:s + len(batch)] = model(**enc).logits.float().softmax(-1)[:, contra_id].cpu()
    score = torch.zeros(len(claims))
    for k, i in enumerate(owner):
        score[i] = max(score[i], contra[k])
    return score

train_pairs = sentence_pairs() if FINETUNE_SENTENCES else []
if FINETUNE_SENTENCES:
    print("微調句對：", len(train_pairs), dict(collections.Counter(n for _, _, n in train_pairs)))
per_model = {}
for name in NLI_MODELS:
    extra = (CLS_SEED, train_pairs) if FINETUNE_SENTENCES else ()
    fp = fingerprint(NLI_PREFIXES[name], name, SPEC_MAX_LEN, EVIDENCE_TOP_K, SPEC_SPLITS["dev"], SPEC_SPLITS["test"], *extra)
    if name == "IDEA-CCNL/Erlangshen-Roberta-330M-NLI" and not FINETUNE_SENTENCES:   # 與 28c 相同的 fingerprint（重複使用其快取）
        fp = fingerprint(NLI_PREFIXES[name], name, 0, SPEC_MAX_LEN, EVIDENCE_TOP_K, SPEC_SPLITS["dev"], SPEC_SPLITS["test"])
    path = PROBS_DIR / f"cls_probs_{NLI_PREFIXES[name]}_{name.split('/')[-1]}_{fp}.pt"
    if path.exists():
        per_model[name] = torch.load(path, map_location="cpu", weights_only=True)
        print("讀取專家分數：", path.name)
        continue
    started = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    assert sum(p.numel() for p in model.parameters()) < MAX_PARAMETERS
    if FINETUNE_SENTENCES:
        model = finetune(model, tok, train_pairs)
    per_model[name] = {split: max_contradiction(claims, evidence, tok, model) for split, (claims, evidence) in SPEC_SPLITS.items()}
    torch.save(per_model[name], path)
    del model
    torch.cuda.empty_cache()
    print(f"{name}：{(time.time() - started) / 60:.1f} 分鐘", flush=True)
spec_r = {split: torch.stack([p[split] for p in per_model.values()]).mean(0) for split in ("dev", "test")}
rn = (gold_ids == R_ID) | (gold_ids == N_ID)
for cut in (0.3, 0.5, 0.7):
    pred_r = spec_r["dev"][rn] > cut
    print(f"  dev refutes／NEI 題目：分數 > {cut} 判 refutes 的正確率 {(pred_r == (gold_ids[rn] == R_ID)).float().mean().item():.4f}")
'''
spec = code_with("refutes／NEI 專家（零樣本、逐句）")
cells[spec]["source"] = SPEC_CELL.strip("\n").splitlines(keepends=True)

DESC = {"d": "Erlangshen-NLI 在 CFEVER 真實 claim 的句對上微調、逐句", "e": "mDeBERTa-v3 XNLI 零樣本、逐句",
        "f": "Erlangshen-NLI＋mDeBERTa-v3 XNLI 零樣本、逐句平均"}[VARIANT]
ev = code_with('PRIMARY = f"submission 28c（本次，24e＋零樣本逐句 NLI 專家）"')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28c（本次，24e＋零樣本逐句 NLI 專家）"', f'PRIMARY = f"submission {TAG}（本次，24e＋{DESC}專家）"')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, f"""
# CFEVER：Submission {TAG} — 24e＋refutes／NEI 專家：{DESC}（與 28b 相同的 gate）

專家對 5 句證據逐句讀（頁面標題：句子, claim），refutes 分數＝最高的 P(矛盾)（多個模型取平均）。
- 28d：`IDEA-CCNL/Erlangshen-Roberta-330M-NLI` 先在 CFEVER 的**真實** claim 句對上微調（證明句＋refutes claim → 矛盾；證明句＋supports claim → 蘊含；
  其他排名靠前的句子 → 中立），不使用任何合成資料。
- 28e：`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`（多語 NLI），零樣本。
- 28f：28c 的 Erlangshen-NLI 與 28e 的 mDeBERTa 零樣本分數平均。

**事先固定**：gate 與混合與 28b 相同（base＝24e；AUC 較高才以 0.5 比例重新分配 refutes／NEI 的機率，否則＝24e）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28c", f"# Report — Submission {TAG}", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + (f"**方法**：submission 24e 的組合；另以 {DESC} 判斷 claim 與每一句證據是否矛盾，"
                       "在 24e 前兩名為 refutes／NEI 的題目上，以事先固定的 gate 與 0.5 比例重新分配這兩類的機率；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
