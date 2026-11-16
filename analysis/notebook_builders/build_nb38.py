# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 38: retry 29e's likely-wrong labels with zero-shot Qwen (thinking mode on).

Likely wrong (no gold on test, so flagged by the ensemble itself): real claims (test id < 32000) where 28o's top-two
probability margin is < 0.2 or the encoders (a) and the LLM groups disagree. On dev the same flag picks 416 claims and
29e is strict-right on 49.5% of them.

Each flagged claim is re-read by Qwen3-0.6B and Qwen3.5-0.8B (no fine-tuning) with thinking on: the model writes its
reasoning, then the A / B / C letter logits after </think> give the answer. Zero-shot without thinking was useless
(Qwen3-0.6B answered supports for 298 of 300 dev claims), so thinking is the point of this run.

Predeclared primary: on flagged claims, replace 29e's label where both retry models agree on a different label.
Reference arms: each model alone, and "both agree and the label is 29e's second choice". Upload rule as usual:
dev strict >= current best + 15 (2363). No training; reads 29e's caches only.
Run from the project root:  python analysis/notebook_builders/build_nb38.py [--force] [--out PATH]
"""
import json
import sys
from pathlib import Path

DEFAULT_OUT = "NLP_HW3_NTHU_115065538_submission38.ipynb"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(DEFAULT_OUT)
SRC = Path("past_notebooks/submission37/NLP_HW3_NTHU_115065538_submission37d.ipynb")
LOADER = "".join(json.loads(SRC.read_text(encoding="utf-8"))["cells"][1]["source"])
assert "def rule_28o" in LOADER and "base29e" in LOADER

INTRO = """# CFEVER：Submission 38 — 重新檢查 29e 可能判錯的標籤（zero-shot Qwen，thinking 模式）

**可能判錯的題目**（test 沒有標準答案，只能用模型自己的訊號）：真實題中，28o 前兩名機率差 < 0.2，或 encoder（a 組）與 LLM 各組的判斷不同。
dev 上同樣的條件挑出 416 題，29e 在其中只有 49.5% strict 正確。

**重試**：Qwen3-0.6B 與 Qwen3.5-0.8B（都 < 1B，不微調）以 thinking 模式先寫推理，再讀 `</think>` 之後 A／B／C 三個字母的 logits。
不開 thinking 的 zero-shot 沒有用（Qwen3-0.6B 對 300 題 dev 有 298 題回答 supports）。

**事先固定的規則**：可能判錯的題目中，兩個模型都同意、且與 29e 不同時，改用它們的標籤。上傳門檻：dev strict ≥ 目前最佳＋15（2363）。
"""

SETUP = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
import os, re, time
from transformers import AutoTokenizer, AutoModelForCausalLM
SMOKE = os.environ.get("SUB38_SMOKE") == "1"
TAG = "submission-38-smoke" if SMOKE else "submission-38"
RETRY_MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"]
MAX_NEW = 64 if SMOKE else 1024        # thinking tokens
MAX_CONTEXT_TOKENS, MAX_CLAIM_TOKENS = 512, 128
BATCH = 16
device = "cuda" if torch.cuda.is_available() else "cpu"

def flags(sp):
    p = rule_28o(sp)
    top2 = p.topk(2, 1)
    margin = top2.values[:, 0] - top2.values[:, 1]
    disagree = group_mean("a", sp).argmax(1) != flat_mean("LMHPWXY", sp).argmax(1)
    real = torch.ones(len(p), dtype=torch.bool) if sp == "dev" else torch.tensor([r["id"] < 32000 for r in test])
    return ((margin < 0.2) | disagree) & real, top2.indices
FLAG, TOP2 = {}, {}
for sp in ("dev", "test"):
    f, t = flags(sp)
    FLAG[sp], TOP2[sp] = f.nonzero().squeeze(1).tolist(), t
    if SMOKE:
        FLAG[sp] = FLAG[sp][:6]
print("可能判錯的題目：dev", len(FLAG["dev"]), "｜test（真實題）", len(FLAG["test"]))
if not SMOKE:
    assert len(FLAG["dev"]) == 416 and len(FLAG["test"]) == 400, "與事先算好的題數不同"

need = {p for sp in EV for i in FLAG[sp] for p, _ in EV[sp][i][:5]}
page_sentences = {}
with open("wiki_pages.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d["id"] in need:
            page_sentences[d["id"]] = {int(r.split("\t")[0]): r.split("\t")[1] for r in d["lines"].split("\n")
                                       if "\t" in r and r.split("\t")[0].isdigit()}
base_title = lambda p: re.sub(r"_\(.*\)$", "", p).replace("_", " ").replace(" ", "")
def build_context(ev):
    return " ".join(base_title(p) + "：" + " ".join(page_sentences.get(p, {}).get(s, "") for s in sorted(s for q, s in ev if q == p))
                    for p in dict.fromkeys(p for p, _ in ev))
CLAIM = {"dev": [r["claim"] for r in dev], "test": [r["claim"] for r in test]}
'''

RETRY = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def user_text(tok, claim, context):
    c = tok.decode(tok.encode(context, add_special_tokens=False)[:MAX_CONTEXT_TOKENS])
    q = tok.decode(tok.encode(claim, add_special_tokens=False)[:MAX_CLAIM_TOKENS])
    return (f"請根據證據判斷敘述。\n證據：{c}\n敘述：{q}\n"
            "選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷（證據沒有提到）\n"
            "請先逐一比對敘述的每個部分與證據，最後只回答一個字母。")

@torch.no_grad()
def retry(name, sp):
    path = OUTPUT_DIR / f"{TAG}-retry-{sp}-{name.split('/')[-1]}.json"   # smoke files are deleted by the runner
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    answer_ids = [tok.encode(x, add_special_tokens=False)[0] for x in "ABC"]
    out, t0 = {}, time.time()
    rows = FLAG[sp]
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        prompts = [tok.apply_chat_template([{"role": "user", "content": user_text(tok, CLAIM[sp][i], build_context(EV[sp][i][:5]))}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True) for i in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        finals = []
        for prompt, text in zip(prompts, texts):
            text = text.replace(tok.pad_token or "<|endoftext|>", "")
            if "</think>" in text:
                think = text[:text.index("</think>") + len("</think>")]
            else:
                think = text.split("<|im_end|>")[0] + "\n</think>"
            finals.append(prompt + think + "\n\n")
        probs = []
        for s in range(0, len(finals), 4):   # last position only: full-vocabulary logits over every position ran out of memory
            enc2 = tok(finals[s:s + 4], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            probs.append(torch.softmax(model(**enc2, logits_to_keep=1).logits[:, -1, answer_ids].float(), 1).cpu())
        probs = torch.cat(probs)
        for i, p, text in zip(batch, probs, texts):
            out[i] = {"probs": p.tolist(), "closed": "</think>" in text, "think_chars": len(text)}
        print(f"  {name} {sp}: {min(start + BATCH, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    path.write_text(json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False), encoding="utf-8")
    return out

RES = {(name, sp): retry(name, sp) for name in RETRY_MODELS for sp in ("dev", "test")}
for name in RETRY_MODELS:
    r = RES[(name, "dev")]
    print(name, "：thinking 有結束的比例", f"{sum(v['closed'] for v in r.values()) / len(r):.1%}",
          "｜平均推理長度", sum(v["think_chars"] for v in r.values()) // len(r), "字元")
'''

EVAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def retry_label(name, sp):
    return {i: max(range(3), key=lambda k: v["probs"][k]) for i, v in RES[(name, sp)].items()}
def arms(sp):
    a, b = (retry_label(n, sp) for n in RETRY_MODELS)
    base = (base29e if sp == "dev" else torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in test29e])).clone()
    out = {}
    for arm in ("Qwen3-0.6B alone", "Qwen3.5-0.8B alone", "both agree (primary)", "both agree, 29e's second choice"):
        pred = base.clone()
        for i in FLAG[sp]:
            if arm == "Qwen3-0.6B alone":
                new = a[i]
            elif arm == "Qwen3.5-0.8B alone":
                new = b[i]
            else:
                new = a[i] if a[i] == b[i] else int(base[i])
                if arm.endswith("second choice") and new != int(TOP2[sp][i, 1]):
                    new = int(base[i])
            pred[i] = new
        out[arm] = pred
    return base, a, b, out

base, a, b, dev_arms = arms("dev")
F = torch.tensor(FLAG["dev"])
print("dev 可能判錯的題目", len(F), "：29e 正確率", f"{(base[F] == gold[F]).float().mean():.1%}",
      "｜Qwen3-0.6B", f"{sum(a[i] == int(gold[i]) for i in FLAG['dev']) / len(F):.1%}",
      "｜Qwen3.5-0.8B", f"{sum(b[i] == int(gold[i]) for i in FLAG['dev']) / len(F):.1%}")
print("重試模型的標籤分布（dev）：", {n: collections.Counter(labels[x] for x in r.values()) for n, r in zip(RETRY_MODELS, (a, b))})
diag = {"29e": {"strict_hits": strict(base)}}
for arm, pred in dev_arms.items():
    fixed = int(((pred == gold) & found & ~((base == gold) & found)).sum())
    broken = int(((base == gold) & found & ~((pred == gold) & found)).sum())
    diag[arm] = {"strict_hits": strict(pred), "changed": int((pred != base).sum()), "fixed": fixed, "broken": broken}
    print(f"  {arm:34s} dev strict {strict(pred)}（29e 2350）｜改判 {int((pred != base).sum())}，修正 {fixed}，弄錯 {broken}")

best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
bar = best["dev_strict"] + best["margin"]
primary = diag["both agree (primary)"]["strict_hits"]
upload = primary >= bar and not SMOKE
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {bar}；本次 {primary}：", "達標" if upload else "未達標")

_, _, _, test_arms = arms("test")
tpred = test_arms["both agree (primary)"]
ev29 = {int(r["id"]): r["predicted_evidence"] for r in sub29e}
rows = []
for n, r in enumerate(test):
    lab = labels[int(tpred[n])]
    lab_out = "NOT ENOUGH INFO" if lab == "NOT ENOUGH INFO" else lab
    if lab_out == test29e[n]:
        evid = ev29[r["id"]]
    else:
        evid = json.dumps([] if lab_out == "NOT ENOUGH INFO" else [list(e) for e in EV["test"][n][:5]], ensure_ascii=False)
    rows.append((r["id"], lab_out, evid))
changed = sum(lab != test29e[n] for n, (_, lab, _) in enumerate(rows))
print("test 與 29e 不同的標籤：", changed, collections.Counter((test29e[n], lab) for n, (_, lab, _) in enumerate(rows) if lab != test29e[n]))
with (OUTPUT_DIR / f"{TAG}.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "predicted_label", "predicted_evidence"])
    w.writerows(rows)
diag["upload"] = upload
diag["test_labels_changed_vs_29e"] = changed
(OUTPUT_DIR / f"{TAG}-dev-diagnostics.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1), encoding="utf-8")
print("已寫出", OUTPUT_DIR / f"{TAG}.csv")
'''


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def write(cells, out):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "nlp-hw3", "language": "python", "name": "nlp-hw3"}},
          "nbformat": 4, "nbformat_minor": 5}
    if out.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{out} already exists; pass --force to overwrite")
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    write([cell("markdown", INTRO), cell("code", LOADER), cell("code", SETUP), cell("code", RETRY), cell("code", EVAL)], OUT)
