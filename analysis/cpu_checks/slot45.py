# 45 (check): context-aware slot-filler for evidence.
# A cross-encoder scores (claim, page title | anchor sentence | candidate sentence) -> "candidate is gold evidence".
# Candidates = the top-5 sentences themselves + lines ±1..±3 around them + line 0 of their pages.
# Trained on train only (top 5 simulated from the sub15 DeBERTa reranker pools); labels are left as 29e's.
# Rule fixed in advance: up to 2 swaps per claim; replace a rank 3-5 slot scoring <= 0.2 with a new candidate scoring >= 0.5.
import os, sys, json, glob, random, collections, time
S = os.path.dirname(os.path.abspath(__file__))
os.chdir("/home/S115065538/nthu-nlp-hw3-cfever")
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
SMOKE = os.environ.get("SLOT45_SMOKE") == "1"
MODEL, LR, EPOCHS, BS, MAXLEN, NEG, SEED = "hfl/chinese-macbert-large", 2e-5, 1, 16, 256, 6, 45
OUT = os.path.join(S, "slot45_scores.json" if not SMOKE else "slot45_scores_smoke.json")
random.seed(SEED); torch.manual_seed(SEED)
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
train, dev, test = rd("train.jsonl"), rd("dev.jsonl"), rd("test.jsonl")
ev20c = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
T5 = {"dev": [[tuple(e) for e in x][:5] for x in ev20c["dev_evidence"]], "test": [[tuple(e) for e in x][:5] for x in ev20c["test_evidence"]]}
pool = []
for f in sorted(glob.glob("bert_student_output/cache/rerank_scores/rerank_scores_sub15_deberta_train?????_*.json")):
    pool += json.load(open(f, encoding="utf-8"))
assert len(pool) == len(train), (len(pool), len(train))
T5["train"] = [[(p, s) for _, p, s in x[:5]] for x in pool]
def gold_union(r):
    if r["label"].upper().startswith("NOT"):
        return None
    return {(a[2], a[3]) for g in r["evidence"] for a in g if a[2] is not None}
tr_idx = [i for i, r in enumerate(train) if gold_union(r)]
hit = np.mean([bool(set(T5["train"][i]) & gold_union(train[i])) for i in tr_idx])
print(f"train S/R claims {len(tr_idx)}; simulated top 5 contains a gold sentence: {hit:.1%}", flush=True)
if SMOKE:
    tr_idx = tr_idx[:300]; dev = dev[:60]; test = test[:60]; T5["dev"] = T5["dev"][:60]; T5["test"] = T5["test"][:60]

pages = {p for sp in ("train", "dev", "test") for x in T5[sp] for p, _ in x}
LINES = {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in pages:
        for ln in d["lines"].split("\n"):
            a = ln.split("\t")
            if a[0].isdigit() and len(a) > 1 and a[1].strip():
                LINES[(d["id"], int(a[0]))] = a[1].replace(" ", "")
import re
title = lambda p: re.sub(r"_\(.*\)$", "", p).replace("_", "")
print("sentences loaded", len(LINES), flush=True)

def candidates(t5):
    """[(candidate, anchor, in_top5)] -- anchor = the top-5 sentence the candidate was found next to (for a top-5 slot: rank 1, or rank 2 for rank 1)."""
    out, seen = [], set()
    for r, e in enumerate(t5):
        anc = t5[1] if r == 0 and len(t5) > 1 else t5[0]
        same = [x for x in t5 if x[0] == e[0] and x != e]
        if same:
            anc = min(same, key=lambda x: abs(x[1] - e[1]))
        out.append((e, anc, True)); seen.add(e)
    for e in t5:
        p, s = e
        for c in [(p, s + d) for d in (1, -1, 2, -2, 3, -3)] + [(p, 0)]:
            if c not in seen and c in LINES:
                out.append((c, e, False)); seen.add(c)
    return out
def text_b(c, anc):
    return f"{title(c[0])}｜{LINES.get(anc, '')[:120]}｜{LINES.get(c, '')}"

# ---- training pairs ----
def views(i):
    """The simulated top 5, plus (for multi-sentence gold sets) a view with one gold sentence kept and the rest of that set
    removed and back-filled from the pool -- so missing gold sentences appear as neighbour candidates, as on dev."""
    t5 = T5["train"][i]; out = [t5]
    for g in train[i]["evidence"]:
        gs = [(a[2], a[3]) for a in g if a[2] is not None]
        if len(gs) >= 2 and gs[0] in t5 or (len(gs) >= 2 and any(x in t5 for x in gs)):
            keep = next(x for x in gs if x in t5)
            drop = set(gs) - {keep}
            fill = [(p, s) for _, p, s in pool[i] if (p, s) not in drop and (p, s) not in t5]
            v = [x for x in t5 if x not in drop]
            v += fill[:5 - len(v)]
            out.append(v)
            break
    return out
pairs = []
npos_new = 0
for i, cs in ((i, c) for i in tr_idx for c in map(candidates, views(i))):
    g = gold_union(train[i]); cl = train[i]["claim"].replace(" ", "")
    pos = [(c, a) for c, a, _ in cs if c in g]
    neg = [(c, a) for c, a, _ in cs if c not in g]
    npos_new += sum(1 for c, a, t in cs if c in g and not t)
    for c, a in pos:
        pairs.append((cl, text_b(c, a), 1))
    for c, a in random.sample(neg, min(NEG, len(neg))):
        pairs.append((cl, text_b(c, a), 0))
random.shuffle(pairs)
print(f"training pairs {len(pairs)} (positive {sum(p[2] for p in pairs)}, of which outside the simulated top 5: {npos_new})", flush=True)

dev_gpu = torch.device("cuda")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(dev_gpu)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * (len(pairs) + BS - 1) // BS
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, k / max(1, int(0.06 * steps))) * max(0.0, (steps - k) / steps))
enc = lambda a, b: tok(a, b, truncation="only_second", max_length=MAXLEN, padding=True, return_tensors="pt").to(dev_gpu)
model.train(); t0 = time.time(); k = 0
for ep in range(EPOCHS):
    for st in range(0, len(pairs), BS):
        b = pairs[st:st + BS]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(**enc([x[0] for x in b], [x[1] for x in b])).logits.squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), torch.tensor([float(x[2]) for x in b], device=dev_gpu))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); k += 1
        if k % 500 == 0:
            print(f"step {k}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
model.eval()

@torch.no_grad()
def score(sp, rows):
    out = []
    for i, r in enumerate(rows):
        cs = candidates(T5[sp][i]); cl = r["claim"].replace(" ", "")
        probs = []
        for st in range(0, len(cs), 64):
            b = cs[st:st + 64]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs += torch.sigmoid(model(**enc([cl] * len(b), [text_b(c, a) for c, a, _ in b])).logits.squeeze(-1).float()).tolist()
        out.append([[c[0], c[1], t, p] for (c, a, t), p in zip(cs, probs)])
        if i % 1000 == 0:
            print(sp, i, flush=True)
    return out
res = {"dev": score("dev", dev), "test": score("test", test), "model": MODEL, "lr": LR, "pairs": len(pairs)}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", OUT, flush=True)
