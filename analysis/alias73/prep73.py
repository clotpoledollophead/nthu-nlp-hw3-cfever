# Written with help from Claude (Anthropic), a generative AI assistant.
"""73 step 1 (CPU): alias-index candidates for slot 5 (user request after 72's ceiling check). Rule fixed before any result:
- Alias index: lines 0-2 of every wiki page; strings after 又稱 / 亦稱 / 又譯 / 又作 / 又名 / 簡稱 / 或稱 / 俗稱 / 原名 / 別名 / 舊稱 /
  通稱 / 全稱 / 譯作 / 也稱 / 或譯 (split on 、或和及/; 2-12 chars) -> page.
- Claims: dev = all S/R-labelled (49 labels, 66 evidence); test = real claims labelled S/R by 66-49 or 66-41c (their 66 evidence).
- Candidate pages: alias strings occurring in the claim or the top-5 text, pages not already in the top 5.
  Candidate sentences: lines 0-2 of those pages; keep the 10 with the most character bigrams shared with claim + top-5 text.
- Sets: [20c top 5 (dev only: scorer check)], 66 top 5 (base), 66 top 4 + candidate.
- Step 3 (decide73.py): replace slot 5 with the best candidate if the mean P(label) of the 6 W/X/Y adapters rises >= 0.10 over the
  66 set (57's gain). BAR: dev strict >= 2374 (66-49's 2371 + 3).
Writes bert_student_output/data/alias73/sets.pkl (score57.py format) and meta.pkl."""
import contextlib, csv, io, json, pickle, re, runpy, collections
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    r = runpy.run_path("analysis/recall68/recall68.py")
dev, dev_pred, E66 = r["dev"], r["dev_pred"], r["E66"]
test = [json.loads(l) for l in open("test.jsonl", encoding="utf-8-sig") if l.strip()]
ev20c = json.load(open("bert_student_output/past_submissions/submission-20c/submission-20c-evidence.json", encoding="utf-8"))
P = "bert_student_output/past_submissions/"
subs = {k: list(csv.DictReader(open(f"{P}submission-{k}/submission-{k}.csv", encoding="utf-8"))) for k in ("66-49", "66-41c")}
test_base = {}
for k in ("66-49", "66-41c"):
    for n, row in enumerate(subs[k]):
        if test[n]["id"] < 32000 and row["predicted_label"] != "NOT ENOUGH INFO" and n not in test_base:
            test_base[n] = [tuple(e) for e in json.loads(row["predicted_evidence"])]
dev_base = {n: [tuple(e) for e in E66[n]] for n in range(3000) if int(dev_pred[n]) != 2}

PAT = re.compile(r"(?:又稱|亦稱|又譯|又作|又名|簡稱|或稱|俗稱|原名|別名|舊稱|通稱|全稱|譯作|也稱|或譯)[爲為]?[「『《 ]*([^，。；（）()「」『』《》]{2,15})")
alias = collections.defaultdict(set); lines3 = {}
def parse(g):
    return {int(x[0]): x[1].strip() for x in (z.split("\t") for z in g["lines"].split("\n")) if len(x) >= 2 and x[0].isdigit() and x[1].strip()}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    g = json.loads(line)
    L = parse(g); first = {k: v for k, v in L.items() if k <= 2}
    if not first: continue
    lines3[g["id"]] = first
    for m in PAT.finditer("".join(first.values()).replace(" ", "")):
        for a in re.split(r"[、或和及/]", m.group(1)):
            a = a.strip(" 」』》")
            if 2 <= len(a) <= 12: alias[a].add(g["id"])
print("alias strings", len(alias))
need = {p for d in (dev_base, test_base) for e in d.values() for p, _ in e} | {p for e in ev20c["dev_evidence"] for p, _ in e}
page_sentences = {}
for line in open("wiki_pages.jsonl", encoding="utf-8"):
    g = json.loads(line)
    if g["id"] in need: page_sentences[g["id"]] = parse(g)
for pid, d in lines3.items():
    page_sentences.setdefault(pid, d)
base_title = lambda page_id: re.sub(r"_\(.*\)$", "", page_id).replace("_", " ").replace(" ", "")
def build_context(evidence):   # = the notebook's build_context
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(page_sentences[page][sid] for sid in sids))
    return " ".join(parts)
bg = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
grams = lambda s: {s[i:j] for i in range(len(s)) for j in range(i + 2, min(len(s), i + 12) + 1)}
def candidates(claim, base):
    top = "".join(page_sentences[p][s] for p, s in base).replace(" ", ""); claim = claim.replace(" ", "")
    pages5 = {p for p, _ in base}
    pages = {p for gm in grams(claim) | grams(top) if gm in alias for p in alias[gm]} - pages5
    q = bg(claim + top)
    sents = [(len(bg(t.replace(" ", "")) & q), p, s) for p in pages for s, t in lines3.get(p, {}).items()]
    return [(p, s) for _, p, s in sorted(sents, key=lambda x: (-x[0], x[1], x[2]))[:10]]
data, meta = {"dev": [], "test": []}, {"dev": [], "test": []}
for n in range(3000):
    sets = [[tuple(e) for e in ev20c["dev_evidence"][n][:5]]]
    cands = []
    if n in dev_base:
        base = dev_base[n]; cands = candidates(dev[n]["claim"], base)
        sets += [base] + [base[:4] + [c] for c in cands]
    data["dev"].append({"i": n, "claim": dev[n]["claim"], "contexts": [build_context(s) for s in sets]})
    meta["dev"].append({"i": n, "sets": sets, "offset": 1})
for n, base in sorted(test_base.items()):
    cands = candidates(test[n]["claim"], base); sets = [base] + [base[:4] + [c] for c in cands]
    data["test"].append({"i": n, "claim": test[n]["claim"], "contexts": [build_context(s) for s in sets]})
    meta["test"].append({"i": n, "sets": sets, "offset": 0})
out = Path("bert_student_output/data/alias73"); out.mkdir(parents=True, exist_ok=True)
pickle.dump(data, open(out / "sets.pkl", "wb")); pickle.dump(meta, open(out / "meta.pkl", "wb"))
# ceiling: dev claims (right label) whose missing gold sentence is among the candidates
gold, gs = r["gold"], r["gold_sets"]
reach = sum(1 for x in meta["dev"] if x["i"] in dev_base and int(gold[x["i"]]) == int(dev_pred[x["i"]]) and
            not any(g <= set(dev_base[x["i"]]) for g in gs[x["i"]]) and any(any(g <= set(s) for g in gs[x["i"]]) for s in x["sets"][2:]))
print(f"sets: dev {sum(len(x['contexts']) for x in data['dev'])}, test {sum(len(x['contexts']) for x in data['test'])}; "
      f"dev claims completed by some candidate set (ceiling): {reach}")
