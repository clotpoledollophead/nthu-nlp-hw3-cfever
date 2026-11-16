# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission36.ipynb: split a claim into sub-claims and verify each one (inference only).

Many of 29e's REFUTES->NEI errors are multi-part claims in which one part is contradicted by the retrieved evidence
(劉文雄是臺灣的演藝圈明星，曾在1989年代表民主進步黨當選最佳男主角). Claim decomposition (Kamoi et al. 2023, WiCE;
Wanner et al. 2024) verifies each part on its own. 36 does it with rules and the SAVED models, no training:
  split   = at ，,；; (clauses shorter than 5 characters join the previous one); needs >= 2 clauses.
  parts   = every clause alone, and for claims with >= 3 clauses also clause 1 + clause k (keeps the subject).
  verify  = the voters with saved weights that read 20c's evidence (a = 4 encoders, M, H, P, W, X, Y = LoRA mini LLMs)
            read each part against the claim's own 5 evidence sentences; a part's probability = mean over the 16 models.
Fixed in advance (before the first dev run):
  primary A = 29e says NEI and some part is REFUTES (argmax) with P(REFUTES) >= 0.6 -> REFUTES.
  also B    = A, and where 29e says NEI, no part is REFUTES and every single clause is SUPPORTS with P >= 0.6 -> SUPPORTS.
  also C    = A, and where 29e says SUPPORTS and some part is REFUTES with P >= 0.8 -> REFUTES.
Applied to real test claims (id < 32000) only; template claims keep 29e. Evidence of changed claims = 20c's.
Safety check: each reloaded model must agree >= 98% with its cache on 300 dev claims (whole claim).
Run from the project root:  python analysis/notebook_builders/build_nb36.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission36.ipynb")
src = Path("analysis/notebook_builders/build_nb32.py").read_text(encoding="utf-8")
ns = {"__name__": "nb32"}
argv, sys.argv = sys.argv, ["build_nb32.py"]
exec(src[:src.index("RERUN = r'''")], ns)   # SETUP / HELPER_CELL as in 32 (from 30d)
sys.argv = argv
SETUP, HELPER_CELL = ns["SETUP"], ns["HELPER_CELL"]
tail = SETUP[SETUP.index("\nmulti = {sp:"):]
SETUP = SETUP.replace(tail, "") + r'''
# 36：把 claim 切成子句。事先固定的規則。
P_REFUTE, P_SUPPORT, P_REFUTE_FROM_SUPPORT, MIN_CLAUSE = 0.6, 0.6, 0.8, 5
def split_claim(claim):
    clauses = []
    for c in re.split(r"[，,；;]", claim.strip().rstrip("。.")):
        c = c.strip()
        if not c:
            continue
        if clauses and len(c) < MIN_CLAUSE:
            clauses[-1] += "，" + c
        else:
            clauses.append(c)
    if len(clauses) >= 2 and len(clauses[0]) < MIN_CLAUSE:
        clauses[1] = clauses[0] + "，" + clauses[1]; clauses = clauses[1:]
    return clauses
def parts_of(claim):
    """回傳 [(子敘述, 是否為單一子句)]；少於 2 個子句時回傳空清單。"""
    cl = split_claim(claim)
    if len(cl) < 2:
        return []
    out = [(c, True) for c in cl]
    if len(cl) >= 3:
        out += [(cl[0] + "，" + c, False) for c in cl[1:]]
    return out
real = {"dev": [True] * len(dev), "test": [r["id"] < 32000 for r in test]}
parts = {sp: [(n, text, single) for n, c in enumerate(claims[sp]) if real[sp][n] for text, single in parts_of(c)] for sp in ("dev", "test")}
for sp in parts:
    print(sp, "可切分的題目：", len({n for n, _, _ in parts[sp]}), "／", sum(real[sp]), "｜子敘述：", len(parts[sp]))
for n in (0, 1, 2):
    print("  ", claims["dev"][n], "→", [t for t, _ in parts_of(claims["dev"][n])])
'''

RERUN = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import hashlib
key = hashlib.sha1(json.dumps([parts, P_REFUTE], ensure_ascii=False).encode()).hexdigest()[:12]
cache_parts = PROBS_DIR / f"rerun_sub36_parts_{key}.pt"
def one(pattern):
    files = [f for f in glob.glob(str(PROBS_DIR / pattern)) if "smoke" not in f]
    assert len(files) == 1, (pattern, files)
    return torch.load(files[0], map_location="cpu", weights_only=True)
old = {"a": {m: one(f"cls_probs_sub20fA_{m.split('/')[-1]}_*.pt") for m in ENCODERS}}
for g, (cache_prefix, _, _) in GROUPS_RERUN.items():
    old[g] = {m: one(f"cls_probs_{cache_prefix}_{m.split('/')[-1]}_*.pt") for m in LLM_MEMBERS}
ctx = {sp: [build_context(x) for x in old_ev[sp]] for sp in ("dev", "test")}
check_idx = random.Random(0).sample(range(len(dev)), 300)
check = ([claims["dev"][n] for n in check_idx], [ctx["dev"][n] for n in check_idx])
inputs = {sp: ([t for _, t, _ in parts[sp]], [ctx[sp][n] for n, _, _ in parts[sp]]) for sp in ("dev", "test")}
if cache_parts.exists():
    sub = torch.load(cache_parts, map_location="cpu", weights_only=True)
else:
    sub, started = {}, time.time()
    to_s = opencc.OpenCC("t2s").convert
    for m in ENCODERS:
        d = next(Path(p) for p in glob.glob(str(CLASSIFIER_DIR / f"cls_model_sub20fA_{m.split('/')[-1]}_*")))
        tok = AutoTokenizer.from_pretrained(d)
        model = AutoModelForSequenceClassification.from_pretrained(d).to(device).eval()
        def run(c, x):
            if m in T2S:
                c, x = [to_s(t) for t in c], [to_s(t) for t in x]
            a, b = (x, c) if m in EVIDENCE_FIRST else (c, x)
            out = torch.empty(len(c), 3)
            with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                for s in range(0, len(c), 16):
                    enc = tok(a[s:s + 16], b[s:s + 16], truncation=True, padding=True, max_length=ENC_MAX_LEN, return_tensors="pt").to(device)
                    out[s:s + 16] = model(**enc).logits.float().softmax(-1).cpu()
            return out
        agree = (run(*check).argmax(1) == old["a"][m]["dev"][check_idx].argmax(1)).float().mean().item()
        print(f"a 組 {m}：整句重新推論與快取一致 {agree:.3f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        assert agree >= 0.98
        sub[f"a|{m}"] = {sp: run(*inputs[sp]) for sp in ("dev", "test")}
        del model; torch.cuda.empty_cache()
    for g, (_, adapter_prefix, recipe) in GROUPS_RERUN.items():
        for m in LLM_MEMBERS:
            short = m.split("/")[-1]
            d = Path(next(p for p in glob.glob(str(CLASSIFIER_DIR / f"{adapter_prefix}_{short}_lora_*"))))
            tok = AutoTokenizer.from_pretrained(m)
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32).to(device)
            letter_ids = [tok.encode(x, add_special_tokens=False)[0] for x in "ABC"]
            if recipe == "H":
                model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)
            model = PeftModel.from_pretrained(model, d).eval()
            answer_ids = torch.tensor(letter_ids, device=device)
            run = lambda c, x: predict_llm(model, tok, encode_prompts(tok, c, x), answer_ids)
            agree = (run(*check).argmax(1) == old[g][m]["dev"][check_idx].argmax(1)).float().mean().item()
            print(f"{g} 組 {m}：整句重新推論與快取一致 {agree:.3f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
            assert agree >= 0.98
            sub[f"{g}|{m}"] = {sp: run(*inputs[sp]) for sp in ("dev", "test")}
            del model; torch.cuda.empty_cache()
    torch.save(sub, cache_parts)
    print(f"子敘述推論完成：{(time.time() - started) / 60:.1f} 分鐘")
'''

COMBINE = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import collections
S_I, R_I, N_I = 0, 1, 2
part_p = {sp: torch.stack([v[sp].float() for v in sub.values()]).mean(0) for sp in ("dev", "test")}   # 16 個模型的平均
by_claim = {sp: collections.defaultdict(list) for sp in ("dev", "test")}
for sp in parts:
    for k, (n, text, single) in enumerate(parts[sp]):
        by_claim[sp][n].append((text, single, part_p[sp][k]))

p29 = {"dev": json.loads((OUTPUT_DIR / "data/dev_predictions_29e.json").read_text(encoding="utf-8"))["pred"]}
sub29e = list(csv.DictReader((OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv").open(encoding="utf-8")))
assert [r["id"] for r in sub29e] == [str(r["id"]) for r in test]
p29["test"] = [r["predicted_label"] for r in sub29e]
p29 = {sp: [labels.index(x) for x in v] for sp, v in p29.items()}

def apply(sp, arm, p_refute=P_REFUTE):
    out, changes = list(p29[sp]), []
    for n, rows in by_claim[sp].items():
        refuted = [(t, float(p[R_I])) for t, _, p in rows if int(p.argmax()) == R_I]
        best = max(refuted, key=lambda r: r[1]) if refuted else None
        if p29[sp][n] == N_I:
            if best and best[1] >= p_refute:
                out[n] = R_I; changes.append((n, "A：子敘述被反駁", best[0], best[1]))
            elif arm == "B" and not refuted and all(int(p.argmax()) == S_I and float(p[S_I]) >= P_SUPPORT for _, single, p in rows if single):
                out[n] = S_I; changes.append((n, "B：每個子句都被支持", "", min(float(p[S_I]) for _, single, p in rows if single)))
        elif arm == "C" and p29[sp][n] == S_I and best and best[1] >= P_REFUTE_FROM_SUPPORT:
            out[n] = R_I; changes.append((n, "C：supports 中有子敘述被反駁", best[0], best[1]))
    return out, changes

def strict(pred):
    hit = 0
    for n, r in enumerate(dev):
        ok = r["label"].upper() == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in grp} <= set(old_ev["dev"][n]) for grp in r["evidence"])
        hit += int(ok and pred[n] == int(gold_ids[n]))
    return hit
gold = gold_ids.tolist()
r2n = lambda p: sum(g == R_I and q == N_I for g, q in zip(gold, p))
n2r = lambda p: sum(g == N_I and q == R_I for g, q in zip(gold, p))
base = strict(p29["dev"])
print(f"29e：dev strict {base}  refutes→NEI {r2n(p29['dev'])}  NEI→refutes {n2r(p29['dev'])}")
assert base == 2350, "無法重現 29e 的 2350"
res = {"29e": {"strict": base}}
for arm in ("A", "B", "C"):
    pred, ch = apply("dev", arm)
    kinds = collections.defaultdict(lambda: [0, 0])
    for n, kind, _, _ in ch:
        kinds[kind][pred[n] != gold[n]] += 1
    res[arm] = {"strict": strict(pred), "refutes_to_nei": r2n(pred), "nei_to_refutes": n2r(pred), "changed": len(ch),
                "by_rule(right,wrong)": dict(kinds)}
    print(f"{arm}：dev strict {res[arm]['strict']}（{res[arm]['strict'] - base:+d}）  refutes→NEI {res[arm]['refutes_to_nei']}  NEI→refutes {res[arm]['nei_to_refutes']}"
          f"  改判 {len(ch)}：", {k: f"對 {v[0]}／錯 {v[1]}" for k, v in kinds.items()})
print("診斷（不採用）：A 在其他門檻下的 dev strict：", {t: strict(apply("dev", "A", t)[0]) for t in (0.4, 0.5, 0.7, 0.8, 0.9)})
pred, ch = apply("dev", "A")
print("A 在 dev 的改判（前 40 題）：")
for n, kind, part, p in ch[:40]:
    print(f"  {'✓' if pred[n] == gold[n] else '✗ gold=' + labels[gold[n]]}  P={p:.2f}  {claims['dev'][n][:48]}  ｜被反駁：{part[:30]}")
'''

FINAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
PRIMARY = "A"
final, ch_t = apply("test", PRIMARY)
print(f"test 改判（真實題，{PRIMARY}）：", len(ch_t), "｜B 會再改", len(apply("test", "B")[1]) - len(ch_t), "、C 會再改", len(apply("test", "C")[1]) - len(ch_t))
for n, kind, part, p in ch_t[:60]:
    print(f"  P={p:.2f}  {claims['test'][n][:50]}  ｜被反駁：{part[:30]}")
best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
passed = res[PRIMARY]["strict"] >= best["dev_strict"] + 15
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {best['dev_strict'] + 15}；36 = {res[PRIMARY]['strict']}", "達標" if passed else "未達標")
with (OUTPUT_DIR / "submission-36.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, r in enumerate(test):
        lab = labels[final[n]]
        ev = sub29e[n]["predicted_evidence"] if final[n] == p29["test"][n] else json.dumps([list(e) for e in old_ev["test"][n]], ensure_ascii=False)
        w.writerow([r["id"], lab, ev])
res["test_changes"] = [{"id": test[n]["id"], "claim": claims["test"][n], "rule": kind, "part": part, "p": p} for n, kind, part, p in ch_t]
res["passed"] = passed
(OUTPUT_DIR / "submission-36-dev-diagnostics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("寫出 submission-36.csv")
'''


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [{"cell_type": "markdown", "metadata": {}, "source": """# CFEVER：Submission 36 — 把 claim 切成子敘述逐一驗證（只推論）

29e 的 refutes→NEI 錯誤中，很多是多子句的 claim，其中一個子句被檢索到的證據反駁。本次不訓練：用**已存的模型**
（a 組 4 個 encoder；M、H、P、W、X、Y 組的 LoRA mini LLM，共 16 個）把每個子敘述對同一題的 5 句證據各判一次（claim decomposition；
Kamoi et al., 2023；Wanner et al., 2024）。

**切分**：在 ，；處切開（少於 5 個字的子句併入前一句），至少 2 個子句；子敘述＝每個子句，另外 3 個子句以上時加上「第 1 句＋第 k 句」（保留主詞）。

**事先固定**：主要結果 A＝29e 判 NEI，且有子敘述被判 refutes（P ≥ 0.6）→ refutes。另外報告 B（A＋所有子句都被支持 → supports）、
C（A＋29e 判 supports 但有子敘述被反駁 P ≥ 0.8 → refutes）。只套用在真實 test 題；樣板題維持 29e。
""".splitlines(keepends=True)}, code(SETUP), code(HELPER_CELL), code(RERUN), code(COMBINE), code(FINAL)]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}}, "nbformat": 4, "nbformat_minor": 5}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
