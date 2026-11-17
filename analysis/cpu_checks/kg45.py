# CPU check for 44a (claim triples vs evidence triples) and 44b (claim adds a quantity / scope the evidence does not state).
# Both are applied, as rules fixed in advance, to 29e's hard REFUTES/NEI claims (merged top two = REFUTES, NEI; margin < 0.2).
import os, sys, json, re, pickle, collections, csv
os.environ["CUDA_VISIBLE_DEVICES"] = ""
S = os.path.dirname(os.path.abspath(__file__))
import numpy as np, torch, opencc
c1 = {}
exec(open(os.path.join(S, "cell1.py"), encoding="utf-8").read(), c1)
gold, found, strict, base, labels, EV, dev, test = c1["gold"], c1["found"], c1["strict"], c1["base29e"], c1["labels"], c1["EV"], c1["dev"], c1["test"]
t2s = opencc.OpenCC("t2s").convert
S_, R_, N_ = 0, 1, 2

# ---- which claims ----
P = {sp: c1["rule_28o"](sp) for sp in ("dev", "test")}
BASE = {"dev": base, "test": torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in c1["test29e"]])}
sel, margin = {}, {}
for sp in ("dev", "test"):
    t2 = P[sp].topk(2, 1); mg = t2.values[:, 0] - t2.values[:, 1]; margin[sp] = mg
    rows = dev if sp == "dev" else test
    sel[sp] = [i for i in range(len(rows)) if set(t2.indices[i].tolist()) == {S_, R_} and (sp == "dev" or rows[i]["id"] < 32000)
               and (sp == "dev" or mg[i] < 0.2)]
print({sp: len(v) for sp, v in sel.items()}, "claims (dev: all REFUTES/NEI top-two; test: hard real ones)")

# ---- sentences ----
need = {(sp, i) for sp in sel for i in sel[sp]}
pages = {p for sp, i in need for p, _ in EV[sp][i][:5]}
sent = {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    d = json.loads(line)
    if d["id"] in pages:
        for ln in d["lines"].split("\n"):
            a = ln.split("\t")
            if a[0].isdigit() and len(a) > 1:
                sent[(d["id"], int(a[0]))] = a[1].replace(" ", "")
base_title = lambda p: re.sub(r"_\(.*\)$", "", p).replace("_", "")

CACHE = os.path.join(S, "kg44_parse.pkl")
PARSE = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
texts = sorted(({(dev if sp == "dev" else test)[i]["claim"].replace(" ", "") for sp, i in need} |
               {sent.get(e, "") for sp, i in need for e in map(tuple, EV[sp][i][:5])}) - {""} - set(PARSE))
print("new texts to parse", len(texts), flush=True)
if texts:
    sys.path.insert(0, S)
    import ckip
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    words = [None] * len(texts)
    for st in range(0, len(order), 64):
        ids = order[st:st + 64]
        for k, tagged in zip(ids, ckip.tag([texts[k][:500] for k in ids])):
            words[k] = [w for w, _ in tagged if w.strip()]
        if st % 2560 == 0:
            print("ckip", st, "/", len(texts), flush=True)
    import stanza
    nlp = stanza.Pipeline("zh-hant", dir="bert_student_output/data/stanza", processors="tokenize,pos,lemma,depparse",
                          tokenize_pretokenized=True, use_gpu=False, verbose=False, download_method=None)
    for st in range(0, len(texts), 256):
        batch = words[st:st + 256]
        doc = nlp([w if w else ["。"] for w in batch])
        for k, s_ in zip(range(st, st + len(batch)), doc.sentences):
            PARSE[texts[k]] = [(w.text, w.upos, w.deprel, w.head) for w in s_.words]
        if st % 2560 == 0:
            print("stanza", st, "/", len(texts), flush=True)
    pickle.dump(PARSE, open(CACHE, "wb"))

# ---- triples ----
PRON = {"他", "她", "它", "其", "該", "本", "此", "牠", "他們", "她們", "該地", "該校", "該片", "本片", "本劇", "該劇", "該公司"}
def subtree(ws, h, skip=("punct",)):
    kids = collections.defaultdict(list)
    for n, (_, _, rel, hd) in enumerate(ws, 1):
        kids[hd].append(n)
    out, stack = set(), [h]
    while stack:
        x = stack.pop(); out.add(x)
        stack += [k for k in kids[x] if ws[k - 1][2] not in skip and ws[k - 1][2] not in ("parataxis", "conj", "advcl", "ccomp", "acl", "acl:relcl")]
    return "".join(ws[k - 1][0] for k in sorted(out))
def triples(text, title=None):
    ws = PARSE.get(text)
    if not ws:
        return []
    out = []
    for h, (w, pos, rel, hd) in enumerate(ws, 1):
        if not (rel in ("root", "parataxis", "conj", "ccomp", "acl:relcl") and pos in ("VERB", "NOUN", "PROPN", "PART", "ADJ", "NUM")):
            continue
        ch = [(n, ws[n - 1]) for n in range(1, len(ws) + 1) if ws[n - 1][3] == h]
        subj = next((subtree(ws, n) for n, c in ch if c[2].startswith("nsubj")), None)
        if subj is None or subj in PRON:
            subj = title
        cop = any(c[2] == "cop" for _, c in ch)
        pred = "是" if cop else w
        objs = [subtree(ws, n) for n, c in ch if c[2] in ("obj", "iobj", "xcomp", "obl", "nmod:tmod", "obl:tmod", "ccomp")]
        if cop:
            objs.append(subtree(ws, h).replace(subj or "", ""))
        for o in objs:
            o = re.sub(r"[，。、；：]", "", o)
            if subj and o and o != subj:
                out.append((subj, pred, o))
    return out
cilin = collections.defaultdict(set)
for line in open("bert_student_output/data/cilin.txt", encoding="utf-8"):
    code, words_ = line.split(" ", 1)[0], line.split()[1:]
    if code.endswith("="):
        for w in words_:
            cilin[w].add(code)
bg = lambda s: {s[k:k + 2] for k in range(len(s) - 1)} | set(s)
def sim(a, b):
    a, b = t2s(a), t2s(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    A, B = bg(a), bg(b)
    return len(A & B) / max(1, min(len(A), len(B)))
def same_pred(a, b):
    a, b = t2s(a), t2s(b)
    return a == b or (cilin.get(a, set()) & cilin.get(b, set())) or (len(a) > 1 and len(b) > 1 and sim(a, b) >= 0.5)
def kg_status(claim, ev, title):
    ct = triples(claim, title)
    et = [t for p, s in ev for t in triples(sent.get((p, s), ""), base_title(p))]
    if not ct:
        return "no triple"
    status = []
    for s, p, o in ct:
        m = [(es, ep, eo) for es, ep, eo in et if sim(s, es) >= 0.5 and same_pred(p, ep)]
        if not m:
            status.append("missing")
        elif any(sim(o, eo) >= 0.6 for _, _, eo in m):
            status.append("supported")
        else:
            status.append("conflict")
    return "conflict" if "conflict" in status else "missing" if "missing" in status else "supported"


def status_of(sp, i):
    rows = dev if sp == "dev" else test
    ev = [tuple(x) for x in EV[sp][i][:5]]
    return kg_status(rows[i]["claim"].replace(" ", ""), ev, base_title(ev[0][0]) if ev else None)
ST = {sp: {i: status_of(sp, i) for i in sel[sp]} for sp in sel}
d_all = [i for i in sel["dev"] if int(gold[i]) in (S_, R_)]
for name, rows in (("all SUPPORTS/REFUTES top-two dev claims", d_all), ("hard ones (margin < 0.2)", [i for i in d_all if margin["dev"][i] < 0.2])):
    print(f"\n{name}: {len(rows)}")
    for k in ("conflict", "missing", "supported", "no triple"):
        r = [i for i in rows if ST["dev"][i] == k]
        if r:
            print(f"   {k:9s}: {len(r):4d} claims, gold REFUTES {np.mean([int(gold[i]) == R_ for i in r]):.2f}, 29e right {np.mean([int(base[i]) == int(gold[i]) for i in r]):.2f}")
J = {o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json")))}
L = "SRN"
def apply(sp, rule):
    pred = BASE[sp].clone()
    for i in sel[sp]:
        if margin[sp][i] >= 0.2:
            continue
        k = ST[sp][i]
        if k == "conflict" and rule in ("both", "conflict"):
            pred[i] = R_
        if k == "supported" and rule in ("both", "supported"):
            pred[i] = S_
    return pred
print()
for rule in ("both", "conflict", "supported"):
    p = apply("dev", rule); ch = p != base
    fx = int((ch & (p == gold) & found).sum()); br = int((ch & (base == gold) & found).sum())
    tp = apply("test", rule); tch = [i for i in range(6000) if tp[i] != BASE["test"][i]]
    jj = [i for i in tch if J.get(test[i]["id"], "-") != "-"]
    print(f"{rule}: dev strict {strict(p)} (29e 2350) | changed {int(ch.sum())}, fixed {fx}, broke {br} | test changed {len(tch)} "
          f"({dict(collections.Counter(L[int(BASE['test'][i])] + '->' + L[int(tp[i])] for i in tch))}); judged {len(jj)}: "
          f"new right {sum(L[int(tp[i])] == J[test[i]['id']] for i in jj)}, 29e right {sum(L[int(BASE['test'][i])] == J[test[i]['id']] for i in jj)}")
# hard test claims status counts
print("test hard S/R:", len(sel["test"]), collections.Counter(ST["test"].values()))

# ===== on top of 41c's labels =====
import csv as _csv
real = {"dev": [True] * len(dev), "test": [r["id"] < 32000 for r in test]}
CAND = {}
for sp in ("dev", "test"):
    top = P[sp].topk(2, dim=1); mg = top.values[:, 0] - top.values[:, 1]
    cand = [i for i in range(len(mg)) if mg[i] < 0.5 and real[sp][i] and int(BASE[sp][i]) in top.indices[i].tolist()]
    CAND[sp] = (cand, [tuple(sorted(int(x) for x in top.indices[i])) for i in cand], mg)
STEP = json.load(open("bert_student_output/cache/rule_step/rule_step_41c_951c23433c00.json"))
def rule41c(sp, prob):
    pred = BASE[sp].clone(); cand, pairs, mg = CAND[sp]
    for n, (i, pair) in enumerate(zip(cand, pairs)):
        if mg[i] >= 0.2: continue
        cur = int(pred[i]); other = pair[1] if cur == pair[0] else pair[0]
        if (prob[n] if other == pair[1] else 1 - prob[n]) >= 0.8: pred[i] = other
    return pred
dev41 = [rule41c("dev", p) for p in STEP["cv_probs"]]
lab = {"supports": 0, "refutes": 1, "not enough info": 2}
m41 = {int(r["id"]): lab[r["predicted_label"].lower()] for r in _csv.DictReader(open("bert_student_output/past_submissions/submission-41c/submission-41c.csv", encoding="utf-8"))}
test41 = torch.tensor([m41[int(r["id"])] for r in test])
chk = rule41c("test", STEP["test_prob"])
print("\n41c rebuilt: dev strict per seed", [strict(p) for p in dev41], "| test rebuild matches csv:", int((chk != test41).sum()) == 0)
def apply_on(b, sp, rule):
    pred = b.clone()
    for i in sel[sp]:
        if margin[sp][i] >= 0.2: continue
        k = ST[sp][i]
        if k == "conflict" and rule in ("both", "conflict"): pred[i] = R_
        if k == "supported" and rule in ("both", "supported"): pred[i] = S_
    return pred
for rule in ("both", "conflict", "supported"):
    res = []
    for b in dev41:
        p = apply_on(b, "dev", rule); ch = p != b
        res.append((strict(p), int(ch.sum()), int((ch & (p == gold) & found).sum()), int((ch & (b == gold) & found).sum())))
    tp = apply_on(test41, "test", rule); tch = [i for i in range(len(test)) if tp[i] != test41[i]]
    jj = [i for i in tch if J.get(test[i]["id"], "-") != "-"]
    print(f"41c + {rule}: dev strict {[r[0] for r in res]} mean {np.mean([r[0] for r in res]):.1f} (41c {np.mean([strict(b) for b in dev41]):.1f}) | "
          f"changed {np.mean([r[1] for r in res]):.1f}, fixed {np.mean([r[2] for r in res]):.1f}, broke {np.mean([r[3] for r in res]):.1f} | "
          f"test changed {len(tch)} ({dict(collections.Counter(L[int(test41[i])] + '->' + L[int(tp[i])] for i in tch))}); judged {len(jj)}: "
          f"new right {sum(L[int(tp[i])] == J[test[i]['id']] for i in jj)}, 41c right {sum(L[int(test41[i])] == J[test[i]['id']] for i in jj)}")
