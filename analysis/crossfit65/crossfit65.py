# Written with help from Claude (Anthropic), a generative AI assistant.
"""65 step 1 (GPU): out-of-fold sub14 rerankers on train, so a slot-5 selector can learn from realistic misses.

Recipe = sub14 (past_notebooks/submission13-14/...submission14.ipynb, cells 11, 12, 14):
- pairs: for each verifiable train claim of the training folds, all gold sentences (positives) + 8 negatives sampled from its
  100-candidate pool without gold (sub14 sampled from a re-preselected pool incl. gold pages; the cached sub15 pool is used here);
  text = claim / "title：sentence"; seed 2026; claims shuffled with random.Random(2026) as in sub14.
- RoBERTa: hfl/chinese-roberta-wwm-ext-large, lr 2e-5. DeBERTa: IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese, t2s input,
  fp32 weights, lr 1e-5. Both: 2 epochs, batch 16, max length 128, bf16 autocast, linear warm-up 10%, clip 1.0.
- Folds: train ids in blocks of 20 (siblings together), 4 folds (seed 0). Fold k's verifiable claims are scored on their
  cached 100-candidate pools by the model trained on the other 3 folds. Weights are NOT saved (disk); only scores.
Usage: CUDA_VISIBLE_DEVICES=0 python analysis/crossfit65/crossfit65.py roberta 0 [--smoke]
Output: bert_student_output/data/crossfit65/scores_<arch>_fold<k>.json = {train index: [[score, page, sid], ...] sorted}"""
import glob, json, math, random, re, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

arch, fold, SMOKE = sys.argv[1], int(sys.argv[2]), "--smoke" in sys.argv
SEED, K, NEG, MAXLEN, BS, EPOCHS = 2026, 4, 8, 128, 16, 2
CFG = {"roberta": ("hfl/chinese-roberta-wwm-ext-large", 2e-5, False), "deberta": ("IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese", 1e-5, True)}
NAME, LR, T2S = CFG[arch]
OUT = Path("bert_student_output/data/crossfit65"); OUT.mkdir(parents=True, exist_ok=True)
out_path = OUT / f"scores_{arch}_fold{fold}{'_smoke' if SMOKE else ''}.json"
if out_path.exists():
    print("already done:", out_path); sys.exit()
device = torch.device("cuda"); AMP = torch.bfloat16
t0 = time.time()
train = [json.loads(l) for l in open("train.jsonl", encoding="utf-8-sig") if l.strip()]
pools = [None] * len(train)
for f in sorted(glob.glob("bert_student_output/cache/rerank_scores/rerank_scores_sub15_roberta_train*.json")):
    start = int(re.search(r"train(\d{5})_", f).group(1))
    for j, row in enumerate(json.load(open(f, encoding="utf-8"))):
        pools[start + j] = [(p, s) for _, p, s in row]
assert all(p is not None for p in pools)
blocks = np.array([r["id"] // 20 for r in train]); ub = np.unique(blocks); rng0 = np.random.RandomState(0); rng0.shuffle(ub)
fold_of = {b: i % K for i, b in enumerate(ub)}; folds = np.array([fold_of[b] for b in blocks])
verifiable = [i for i, r in enumerate(train) if r["label"].upper() != "NOT ENOUGH INFO"]
need = {p for i in verifiable for p, _ in pools[i]} | {a[2] for i in verifiable for g in train[i]["evidence"] for a in g}
ps = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        g = json.loads(line)
        if g["id"] in need:
            d = {}
            for raw in g["lines"].split("\n"):
                parts = raw.split("\t")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].strip():
                    d[int(parts[0])] = parts[1].strip()
            ps[g["id"]] = d
base_title = lambda pid: re.sub(r"_\(.*\)$", "", pid).replace("_", " ").replace(" ", "")
text = lambda p, s: base_title(p) + "：" + ps[p][s]
if T2S:
    import opencc
    conv = opencc.OpenCC("t2s").convert
else:
    conv = lambda x: x
print(f"[{arch} fold {fold}] data loaded in {(time.time() - t0) / 60:.1f} min; pages {len(ps)}", flush=True)

rng = random.Random(SEED)
rows = [i for i in verifiable if folds[i] != fold]; rng.shuffle(rows)
firsts, seconds, targets = [], [], []
for i in rows:
    gold = sorted({(a[2], a[3]) for g in train[i]["evidence"] for a in g if a[3] in ps.get(a[2], {})})
    if not gold:
        continue
    pool = [c for c in pools[i] if c not in gold and c[1] in ps.get(c[0], {})]
    negs = rng.sample(pool, min(NEG, len(pool)))
    for (p, s), y in [(g, 1) for g in gold] + [(n, 0) for n in negs]:
        firsts.append(conv(train[i]["claim"])); seconds.append(conv(text(p, s))); targets.append(y)
if SMOKE:
    firsts, seconds, targets = firsts[:2000], seconds[:2000], targets[:2000]
print(f"pairs {len(firsts)}, positives {sum(targets)}", flush=True)

torch.manual_seed(SEED)
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME, dtype=torch.float32, num_labels=2).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
per_epoch = math.ceil(len(firsts) / BS); total = EPOCHS * per_epoch
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
order = list(range(len(firsts))); orng = random.Random(SEED)
for ep in range(EPOCHS):
    model.train(); orng.shuffle(order); tl = 0.0; te = time.time()
    for step, st in enumerate(range(0, len(order), BS), 1):
        b = order[st:st + BS]
        x = tok([firsts[i] for i in b], [seconds[i] for i in b], truncation=True, padding=True, max_length=MAXLEN, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=AMP):
            loss = model(**x, labels=torch.tensor([targets[i] for i in b], device=device)).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        tl += loss.item()
        if step % 1000 == 0:
            print(f"  epoch {ep + 1} step {step}/{per_epoch} loss {tl / step:.4f} ({(time.time() - te) / step * per_epoch / 60:.0f} min/epoch est.)", flush=True)
    print(f"epoch {ep + 1} done, loss {tl / max(step, 1):.4f}, {(time.time() - te) / 60:.1f} min", flush=True)

model.eval()
score_rows = [i for i in verifiable if folds[i] == fold]
if SMOKE:
    score_rows = score_rows[:50]
F, S2, own, flat = [], [], [], []
for i in score_rows:
    for p, s in pools[i]:
        if s in ps.get(p, {}):
            F.append(conv(train[i]["claim"])); S2.append(conv(text(p, s))); own.append(i); flat.append((p, s))
srt = sorted(range(len(F)), key=lambda j: len(F[j]) + len(S2[j])); sc = torch.empty(len(F))
with torch.no_grad(), torch.autocast("cuda", dtype=AMP):
    for st in range(0, len(srt), 128):
        b = srt[st:st + 128]
        x = tok([F[j] for j in b], [S2[j] for j in b], truncation=True, padding=True, max_length=MAXLEN, return_tensors="pt").to(device)
        lg = model(**x).logits.float().cpu(); sc[b] = lg[:, 1] - lg[:, 0]
res = {}
for j, i in enumerate(own):
    res.setdefault(i, []).append([float(sc[j]), *flat[j]])
res = {i: sorted(v, key=lambda r: -r[0]) for i, v in res.items()}
hit = sum(any({(a[2], a[3]) for a in g} <= {(p, s) for _, p, s in res[i][:5]} for g in train[i]["evidence"]) for i in res)
print(f"OOF fold {fold} {arch}: claims scored {len(res)}, R@5 {hit / max(1, len(res)):.4f}, total {(time.time() - t0) / 60:.1f} min", flush=True)
json.dump(res, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", out_path)
