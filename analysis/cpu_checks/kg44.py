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
R_, N_ = 1, 2

# ---- which claims ----
P = {sp: c1["rule_28o"](sp) for sp in ("dev", "test")}
BASE = {"dev": base, "test": torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in c1["test29e"]])}
sel, margin = {}, {}
for sp in ("dev", "test"):
    t2 = P[sp].topk(2, 1); mg = t2.values[:, 0] - t2.values[:, 1]; margin[sp] = mg
    rows = dev if sp == "dev" else test
    sel[sp] = [i for i in range(len(rows)) if set(t2.indices[i].tolist()) == {R_, N_} and (sp == "dev" or rows[i]["id"] < 32000)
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
if os.path.exists(CACHE):
    PARSE = pickle.load(open(CACHE, "rb"))
else:
    texts = sorted({(dev if sp == "dev" else test)[i]["claim"].replace(" ", "") for sp, i in need} |
                   {sent.get(e, "") for sp, i in need for e in map(tuple, EV[sp][i][:5])} - {""})
    sys.path.insert(0, S)
    import ckip   # CKIP word segmentation (bert-base-chinese-ws); stanza parses the CKIP words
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
    PARSE = {}
    for st in range(0, len(texts), 256):
        batch = [w for w in words[st:st + 256]]
        doc = nlp([w if w else ["。"] for w in batch])
        for k, s in zip(range(st, st + len(batch)), doc.sentences):
            PARSE[texts[k]] = [(w.text, w.upos, w.deprel, w.head) for w in s.words]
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

# ---- 44b: quantity / scope added by the claim ----
SCOPE = ["超過", "多於", "以上", "以下", "不到", "少於", "不足", "至少", "最多", "第一", "首位", "首個", "首次", "首座", "首部", "首家",
         "唯一", "只有", "僅", "全部", "所有", "至今", "從未", "從來", "一直", "最", "多年", "大約", "約", "幾乎", "總共", "共有", "整個"]
CNUM = "一二三四五六七八九十百千萬兩"
QTY = re.compile(rf"([\d,，.]+|[{CNUM}]+)(多|餘|幾|以上|以下)")
def scope_flag(claim, ev_text):
    c, e = claim.replace(" ", ""), ev_text
    if any(x in c and x not in e for x in SCOPE):
        return True
    for m in QTY.finditer(c):
        if m.group(0) not in e:
            return True
    return False

def status_of(sp, i):
    rows = dev if sp == "dev" else test
    claim = rows[i]["claim"].replace(" ", "")
    ev = [tuple(x) for x in EV[sp][i][:5]]
    title = base_title(ev[0][0]) if ev else None
    ev_text = "".join(sent.get(x, "") for x in ev)
    return kg_status(claim, ev, title), scope_flag(claim, ev_text)
ST = {sp: {i: status_of(sp, i) for i in sel[sp]} for sp in sel}

# ---- does the signal separate REFUTES from NEI? ----
d_all = [i for i in sel["dev"] if int(gold[i]) in (R_, N_)]
for name, rows in (("all REFUTES/NEI top-two dev claims", d_all), ("hard ones (margin < 0.2)", [i for i in d_all if margin["dev"][i] < 0.2])):
    print(f"\n{name}: {len(rows)}")
    for k in ("conflict", "missing", "supported", "no triple"):
        r = [i for i in rows if ST["dev"][i][0] == k]
        if r:
            print(f"   44a {k:9s}: {len(r):4d} claims, gold REFUTES {np.mean([int(gold[i]) == R_ for i in r]):.2f}, 29e right {np.mean([int(base[i]) == int(gold[i]) for i in r]):.2f}")
    for flag in (True, False):
        r = [i for i in rows if ST["dev"][i][1] == flag]
        if r:
            print(f"   44b scope flag {flag!s:5s}: {len(r):4d} claims, gold REFUTES {np.mean([int(gold[i]) == R_ for i in r]):.2f}, 29e right {np.mean([int(base[i]) == int(gold[i]) for i in r]):.2f}")

# ---- the two rules on top of 29e, fixed in advance ----
J = {o["id"]: o["judged"] for o in json.load(open(os.path.join(S, "judged110.json")))}
L = "SRN"
def apply(sp, rule):
    pred = BASE[sp].clone()
    for i in sel[sp]:
        if margin[sp][i] >= 0.2:
            continue
        k, flag = ST[sp][i]
        if rule == "44a":
            new = R_ if k == "conflict" else N_ if k == "missing" else None
        else:
            new = N_ if flag else None
        if new is not None:
            pred[i] = new
    return pred
print()
for rule in ("44a", "44b"):
    p = apply("dev", rule); ch = p != base
    fx = int((ch & (p == gold) & found).sum()); br = int((ch & (base == gold) & found).sum())
    tp = apply("test", rule); tch = [i for i in range(6000) if tp[i] != BASE["test"][i]]
    jj = [i for i in tch if J.get(test[i]["id"], "-") != "-"]
    print(f"{rule}: dev strict {strict(p)} (29e 2350) | changed {int(ch.sum())}, fixed {fx}, broke {br} | test changed {len(tch)} "
          f"({dict(collections.Counter(L[int(BASE['test'][i])] + '->' + L[int(tp[i])] for i in tch))}); judged {len(jj)}: "
          f"new right {sum(L[int(tp[i])] == J[test[i]['id']] for i in jj)}, 29e right {sum(L[int(BASE['test'][i])] == J[test[i]['id']] for i in jj)}")
# a few examples
for i in [i for i in d_all if margin["dev"][i] < 0.2][:6]:
    print(" ", dev[i]["claim"], "| gold", labels[int(gold[i])], "| 44a", ST["dev"][i][0], "| 44b", ST["dev"][i][1], "|", triples(dev[i]["claim"].replace(" ", ""), base_title(EV["dev"][i][0][0]))[:3])

# follow-up (after seeing the results): conflict-only variant of 44a
def apply_conflict(sp):
    pred = BASE[sp].clone()
    for i in sel[sp]:
        if margin[sp][i] < 0.2 and ST[sp][i][0] == "conflict":
            pred[i] = R_
    return pred
p = apply_conflict("dev"); ch = p != base
fx = int((ch & (p == gold) & found).sum()); br = int((ch & (base == gold) & found).sum())
tp = apply_conflict("test"); tch = [i for i in range(6000) if tp[i] != BASE["test"][i]]
jj = [i for i in tch if J.get(test[i]["id"], "-") != "-"]
print(f"44a conflict only (-> REFUTES): dev strict {strict(p)} | changed {int(ch.sum())}, fixed {fx}, broke {br} | test changed {len(tch)}; judged {len(jj)}: new right {sum(L[int(tp[i])] == J[test[i]['id']] for i in jj)}, 29e right {sum(L[int(BASE['test'][i])] == J[test[i]['id']] for i in jj)}")
