# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 38c: Qwen3.5-0.8B re-decides 29e's likely-wrong labels between the ensemble's top two labels.

Replaces 38b (stopped). Lessons from 38 and the CPU two-option test:
  - Qwen3-0.6B is a coin flip on the top-two choice (51%), so only Qwen3.5-0.8B (58% in 38) is used;
  - Qwen3.5-0.8B never closed its thinking within 1,024 tokens (mean 3,150 characters), so the budget is 3,072;
  - offering only the two candidate labels helped Qwen3-0.6B (51% -> 56%), so the prompt lists just those two, in a fixed
    label order (not by probability, to avoid position bias), with the contradicted / not-mentioned rule spelled out;
  - showing 29e's probabilities did not help (the model ignored them), so they are not shown.
Same flagged claims as 38 (dev 416, real test 400). 2 sampled reasoning paths (temperature 0.6, top-p 0.95), each scored
on the A / B letters after </think>, averaged.
Predeclared primary: switch to the other top-two label when its mean probability is >= 0.65. Reference: thresholds
0.5–0.8, single path, and the top-two accuracy against 29e's 62.1%. Upload rule: dev strict >= current best + 15 (2363).
Run from the project root:  python analysis/notebook_builders/build_nb38c.py [--force] [--out PATH]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_nb38 as b38  # noqa: E402

DEFAULT_OUT = "NLP_HW3_NTHU_115065538_submission38c.ipynb"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(DEFAULT_OUT)

INTRO = """# CFEVER：Submission 38c — Qwen3.5-0.8B 在 ensemble 前兩名之間重新判斷 29e 可能判錯的標籤

取代 38b（已停止）。根據 38 與 CPU 上兩個選項的測試：
- Qwen3-0.6B 在前兩名之間只有 51%（像擲硬幣），只用 Qwen3.5-0.8B（38 中 58%）。
- Qwen3.5-0.8B 在 1,024 個 token 內從未結束推理（平均 3,150 字元），推理上限提高到 3,072。
- 只給兩個候選選項讓 Qwen3-0.6B 從 51% 提高到 56%：提示只列出前兩名（依固定的標籤順序，不依機率，避免位置偏誤），並寫出「矛盾」與「沒提到」的判斷規則。
- 顯示 29e 的機率沒有幫助（模型忽略它），所以不顯示。

與 38 相同的題目（dev 416、test 真實題 400）。每題取樣 2 條推理（temperature 0.6、top-p 0.95），讀 `</think>` 之後 A／B 的機率再平均。

**事先固定的規則**：另一個前兩名標籤的平均機率 ≥ 0.65 時改判。上傳門檻：dev strict ≥ 目前最佳＋15（2363）。
"""

SETUP = b38.SETUP.replace('SUB38_SMOKE', 'SUB38C_SMOKE').replace('"submission-38-smoke" if SMOKE else "submission-38"',
                                                                  '"submission-38c-smoke" if SMOKE else "submission-38c"')
SETUP = SETUP.replace('RETRY_MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"]', 'RETRY_MODELS = ["Qwen/Qwen3.5-0.8B"]')
SETUP = SETUP.replace("MAX_NEW = 64 if SMOKE else 1024", "MAX_NEW = 64 if SMOKE else 3072")
SETUP = SETUP.replace("BATCH = 16", "BATCH = 8\nSAMPLES = 2\nTEMPERATURE, TOP_P = 0.6, 0.95")
for must in ("SUB38C_SMOKE", "submission-38c-smoke", 'RETRY_MODELS = ["Qwen/Qwen3.5-0.8B"]', "else 3072", "SAMPLES = 2"):
    assert must in SETUP, must

RETRY = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
DESC = {0: "證據支持敘述", 1: "證據反駁敘述：證據中有內容與敘述矛盾", 2: "證據不足以判斷：證據沒有提到敘述的某些內容，但也沒有矛盾"}
def options(sp, i):
    return sorted((int(TOP2[sp][i, 0]), int(TOP2[sp][i, 1])))   # fixed label order, not probability order

def user_text(tok, claim, context, pair):
    c = tok.decode(tok.encode(context, add_special_tokens=False)[:MAX_CONTEXT_TOKENS])
    q = tok.decode(tok.encode(claim, add_special_tokens=False)[:MAX_CLAIM_TOKENS])
    return (f"請根據證據判斷敘述。\n證據：{c}\n敘述：{q}\n只有兩個可能：\nA {DESC[pair[0]]}\nB {DESC[pair[1]]}\n"
            "請把敘述拆成幾個重點（人物、事物、時間、地點、數字、關係），逐一在證據中找對應的句子，"
            "判斷是一致、矛盾，還是證據沒提到；注意名稱、數字、時間是否完全相同。最後只回答一個字母。")

@torch.no_grad()
def retry(name, sp):
    path = OUTPUT_DIR / f"{TAG}-retry-{sp}-{name.split('/')[-1]}.json"   # smoke files are deleted by the runner
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()
    answer_ids = [tok.encode(x, add_special_tokens=False)[0] for x in "AB"]
    out, t0 = {}, time.time()
    rows = FLAG[sp]
    for start in range(0, len(rows), BATCH):
        batch = rows[start:start + BATCH]
        prompts = [tok.apply_chat_template([{"role": "user", "content": user_text(tok, CLAIM[sp][i], build_context(EV[sp][i][:5]), options(sp, i))}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True) for i in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        torch.manual_seed(2038 + start)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                             num_return_sequences=SAMPLES, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        finals, closed = [], []
        for k, text in enumerate(texts):
            text = text.replace(tok.pad_token or "<|endoftext|>", "")
            closed.append("</think>" in text)
            think = text[:text.index("</think>") + len("</think>")] if "</think>" in text else text.split("<|im_end|>")[0] + "\n</think>"
            finals.append(prompts[k // SAMPLES] + think + "\n\n")
        probs = []
        for s in range(0, len(finals), 4):
            enc2 = tok(finals[s:s + 4], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            probs.append(torch.softmax(model(**enc2, logits_to_keep=1).logits[:, -1, answer_ids].float(), 1).cpu())
        probs = torch.cat(probs)
        for j, i in enumerate(batch):
            rng = slice(j * SAMPLES, (j + 1) * SAMPLES)
            out[i] = {"options": options(sp, i), "samples": probs[rng].tolist(), "closed": sum(closed[rng]),
                      "think_chars": sum(len(t) for t in texts[rng]) // SAMPLES}
        print(f"  {name} {sp}: {min(start + BATCH, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    path.write_text(json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False), encoding="utf-8")
    return out

NAME = RETRY_MODELS[0]
RES = {sp: retry(NAME, sp) for sp in ("dev", "test")}
r = RES["dev"]
print(NAME, "：thinking 有結束的比例", f"{sum(v['closed'] for v in r.values()) / (SAMPLES * len(r)):.1%}",
      "｜平均推理長度", sum(v["think_chars"] for v in r.values()) // len(r), "字元")
'''

EVAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
SHARE = 0.65
def base_labels(sp):
    if sp == "dev":
        return base29e.clone()
    return torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in test29e])

def choice_prob(sp, i, paths=None):
    """(label_a, label_b) and the mean probability of each over the sampled paths."""
    v = RES[sp][i]
    s = torch.tensor(v["samples"][:paths] if paths else v["samples"]).mean(0)
    return v["options"], s

def apply(sp, share, paths=None):
    pred = base_labels(sp)
    for i in FLAG[sp]:
        (la, lb), s = choice_prob(sp, i, paths)
        cur = int(pred[i])
        other = lb if cur == la else la if cur == lb else None
        if other is None:          # 29e's label is not among the top two (a swap flip): keep it
            continue
        if float(s[0 if other == la else 1]) >= share:
            pred[i] = other
    return pred

base = base_labels("dev")
F = FLAG["dev"]
two = [i for i in F if int(gold[i]) in RES["dev"][i]["options"]]
pick = lambda i: (lambda o, s: o[0] if s[0] >= s[1] else o[1])(*choice_prob("dev", i))
print(f"dev 可能判錯的題目 {len(F)}；標準答案在前兩名之中 {len(two)} 題")
print(f"  在這 {len(two)} 題中二選一：Qwen3.5-0.8B {sum(pick(i) == int(gold[i]) for i in two) / len(two):.1%} ｜29e {sum(int(base[i]) == int(gold[i]) for i in two) / len(two):.1%}（38：58.0%）")
print("  Qwen3.5-0.8B 選的標籤：", collections.Counter(labels[pick(i)] for i in F))
diag = {"29e": {"strict_hits": strict(base)}}
for name, share, paths in [("primary: other label if mean prob >= 0.65", SHARE, None), ("single path, >= 0.65", SHARE, 1)] + \
                          [(f"threshold {t}", t, None) for t in (0.5, 0.55, 0.6, 0.7, 0.75, 0.8)]:
    pred = apply("dev", share, paths)
    fixed = int(((pred == gold) & found & ~((base == gold) & found)).sum())
    broken = int(((base == gold) & found & ~((pred == gold) & found)).sum())
    diag[name] = {"strict_hits": strict(pred), "changed": int((pred != base).sum()), "fixed": fixed, "broken": broken}
    print(f"  {name:44s} dev strict {strict(pred)}（29e 2350）｜改判 {int((pred != base).sum())}，修正 {fixed}，弄錯 {broken}")

best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
bar = best["dev_strict"] + best["margin"]
primary = diag["primary: other label if mean prob >= 0.65"]["strict_hits"]
upload = primary >= bar and not SMOKE
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {bar}；本次 {primary}：", "達標" if upload else "未達標")

tpred = apply("test", SHARE)
ev29 = {int(row["id"]): row["predicted_evidence"] for row in sub29e}
rows = []
for n, row in enumerate(test):
    lab = labels[int(tpred[n])]
    evid = ev29[row["id"]] if lab == test29e[n] else json.dumps([] if lab == "NOT ENOUGH INFO" else [list(e) for e in EV["test"][n][:5]], ensure_ascii=False)
    rows.append((row["id"], lab, evid))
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

if __name__ == "__main__":
    b38.write([b38.cell("markdown", INTRO), b38.cell("code", b38.LOADER), b38.cell("code", SETUP),
               b38.cell("code", RETRY), b38.cell("code", EVAL)], OUT)
