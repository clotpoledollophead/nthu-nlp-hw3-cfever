# Written with help from Claude (Anthropic), a generative AI assistant.
"""Submission 38b: a more thorough re-check and re-classification of 29e's likely-wrong labels.

Same flagged claims as 38 (dev 416, real test 400; 28o margin < 0.2 or encoders vs LLMs disagree) and the same two
zero-shot models (Qwen3-0.6B, Qwen3.5-0.8B, thinking on), but:
  1. a step-by-step prompt: split the claim into its facts (who, what, when, where, numbers), find each one in the
     evidence, mark it consistent / contradicted / not mentioned, then decide (any contradiction -> B, all consistent
     -> A, otherwise C);
  2. self-consistency: SAMPLES sampled reasoning paths per model (Qwen's thinking settings: temperature 0.6, top-p 0.95),
     each scored on the A / B / C letters after </think>; the retry score is the mean over models and paths;
  3. re-classification between the ensemble's top two labels only (the third label is almost never right on these
     claims), so the retry only has to order two options;
  4. the retry is combined with the ensemble instead of overriding it.
Predeclared primary: on flagged claims, take 29e's second choice when the retry's share for it (over the top two) is
>= 0.65. Reference arms: each model alone, the 3-way retry majority, and an equal blend of 28o's probabilities and the
retry. Upload rule: dev strict >= current best + 15 (2363).
Run from the project root:  python analysis/notebook_builders/build_nb38b.py [--force] [--out PATH]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_nb38 as b38  # noqa: E402

DEFAULT_OUT = "NLP_HW3_NTHU_115065538_submission38b.ipynb"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(DEFAULT_OUT)

INTRO = """# CFEVER：Submission 38b — 更仔細地重新檢查並重新分類 29e 可能判錯的標籤

與 38 相同的題目（dev 416 題、test 真實題 400 題）與模型（Qwen3-0.6B、Qwen3.5-0.8B，zero-shot，thinking 模式），但：
1. **逐步的提示**：把敘述拆成重點（人、事、時、地、數字），逐一在證據中找對應的句子，標成一致／矛盾／沒提到，再決定（有矛盾 → B；全部一致 → A；否則 → C）。
2. **多次推理（self-consistency）**：每個模型取樣多條推理（temperature 0.6、top-p 0.95），各自讀 `</think>` 之後 A／B／C 的機率，再平均。
3. **只在 ensemble 的前兩名之間重新分類**：這些題目的第三名幾乎不會是對的，重試只需要排序兩個選項。
4. **與 ensemble 結合**，而不是直接取代。

**事先固定的規則**：可能判錯的題目中，若重試在前兩名之間給 29e 第二名的比例 ≥ 0.65，改用第二名。上傳門檻：dev strict ≥ 目前最佳＋15（2363）。
"""

SETUP = b38.SETUP.replace('SUB38_SMOKE', 'SUB38B_SMOKE').replace('"submission-38-smoke" if SMOKE else "submission-38"',
                                                                  '"submission-38b-smoke" if SMOKE else "submission-38b"')
assert SETUP.count("SUB38B_SMOKE") == 1 and "submission-38b-smoke" in SETUP
SETUP = SETUP.replace("BATCH = 16", "BATCH = 8\nSAMPLES = 2 if SMOKE else 4\nTEMPERATURE, TOP_P = 0.6, 0.95")
assert "SAMPLES" in SETUP

RETRY = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
def user_text(tok, claim, context):
    c = tok.decode(tok.encode(context, add_special_tokens=False)[:MAX_CONTEXT_TOKENS])
    q = tok.decode(tok.encode(claim, add_special_tokens=False)[:MAX_CLAIM_TOKENS])
    return (f"請根據證據判斷敘述。\n證據：{c}\n敘述：{q}\n"
            "選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷（證據沒有提到）\n"
            "請依照以下步驟思考：\n"
            "1. 把敘述拆成幾個重點（人物、事物、時間、地點、數字、關係）。\n"
            "2. 每個重點在證據中找對應的句子，判斷是「一致」、「矛盾」，還是「證據沒提到」。注意名稱、數字、時間是否完全相同。\n"
            "3. 有任何重點與證據矛盾 → B；所有重點都與證據一致 → A；沒有矛盾、但有重點證據沒提到 → C。\n"
            "最後只回答一個字母。")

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
        torch.manual_seed(SEED_38B + start)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                             num_return_sequences=SAMPLES, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        finals, closed = [], []
        for k, text in enumerate(texts):
            prompt = prompts[k // SAMPLES]
            text = text.replace(tok.pad_token or "<|endoftext|>", "")
            closed.append("</think>" in text)
            think = text[:text.index("</think>") + len("</think>")] if "</think>" in text else text.split("<|im_end|>")[0] + "\n</think>"
            finals.append(prompt + think + "\n\n")
        probs = []
        for s in range(0, len(finals), 4):   # last position only: full-vocabulary logits over every position ran out of memory
            enc2 = tok(finals[s:s + 4], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            probs.append(torch.softmax(model(**enc2, logits_to_keep=1).logits[:, -1, answer_ids].float(), 1).cpu())
        probs = torch.cat(probs)
        for j, i in enumerate(batch):
            rng = slice(j * SAMPLES, (j + 1) * SAMPLES)
            out[i] = {"samples": probs[rng].tolist(), "closed": sum(closed[rng]), "think_chars": sum(len(t) for t in texts[rng]) // SAMPLES}
        print(f"  {name} {sp}: {min(start + BATCH, len(rows))}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    path.write_text(json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False), encoding="utf-8")
    return out

SEED_38B = 2038
RES = {(name, sp): retry(name, sp) for name in RETRY_MODELS for sp in ("dev", "test")}
for name in RETRY_MODELS:
    r = RES[(name, "dev")]
    print(name, "：thinking 有結束的比例", f"{sum(v['closed'] for v in r.values()) / (SAMPLES * len(r)):.1%}",
          "｜平均推理長度", sum(v["think_chars"] for v in r.values()) // len(r), "字元")
'''

EVAL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
SHARE = 0.65
def retry_mean(sp, names=None):
    names = names or RETRY_MODELS
    out = {}
    for i in FLAG[sp]:
        samples = [s for n in names for s in RES[(n, sp)][i]["samples"]]
        out[i] = torch.tensor(samples).mean(0)
    return out

def base_labels(sp):
    if sp == "dev":
        return base29e.clone()
    return torch.tensor([labels.index(x) if x in labels else labels.index(x.lower()) for x in test29e])

def arms(sp):
    base, p28 = base_labels(sp), rule_28o(sp)
    out = {}
    for arm, names in (("primary: second choice if share >= 0.65", None), ("Qwen3-0.6B alone (same rule)", [RETRY_MODELS[0]]),
                       ("Qwen3.5-0.8B alone (same rule)", [RETRY_MODELS[1]]), ("3-way retry majority", None),
                       ("blend: 28o + retry, equal", None)):
        r = retry_mean(sp, names)
        pred = base.clone()
        for i in FLAG[sp]:
            first, second = int(TOP2[sp][i, 0]), int(TOP2[sp][i, 1])
            if arm.startswith("3-way"):
                votes = collections.Counter(int(torch.tensor(s).argmax()) for n in RETRY_MODELS for s in RES[(n, sp)][i]["samples"])
                lab, c = votes.most_common(1)[0]
                if c >= 0.75 * sum(votes.values()):
                    pred[i] = lab
            elif arm.startswith("blend"):
                pred[i] = int((p28[i] + r[i]).argmax())
            else:
                share = float(r[i][second] / (r[i][first] + r[i][second]))
                if share >= SHARE:
                    pred[i] = second
                elif int(base[i]) not in (first, second):   # 29e's swap flip: keep it
                    pass
        out[arm] = pred
    return base, out

base, dev_arms = arms("dev")
F = FLAG["dev"]
r = retry_mean("dev")
two = [i for i in F if int(gold[i]) in (int(TOP2["dev"][i, 0]), int(TOP2["dev"][i, 1]))]
pick = lambda i: int(TOP2["dev"][i, 0]) if r[i][TOP2["dev"][i, 0]] >= r[i][TOP2["dev"][i, 1]] else int(TOP2["dev"][i, 1])
print(f"dev 可能判錯的題目 {len(F)}：標準答案在前兩名之中 {len(two)} 題")
print(f"  在這 {len(two)} 題中排序前兩名：29e {sum(int(base[i]) == int(gold[i]) for i in two) / len(two):.1%} ｜重試 {sum(pick(i) == int(gold[i]) for i in two) / len(two):.1%}")
print("  重試（三類 argmax）正確率", f"{sum(int(r[i].argmax()) == int(gold[i]) for i in F) / len(F):.1%}",
      "｜29e", f"{sum(int(base[i]) == int(gold[i]) for i in F) / len(F):.1%}",
      "｜重試標籤分布", collections.Counter(labels[int(r[i].argmax())] for i in F))
diag = {"29e": {"strict_hits": strict(base)}}
for arm, pred in dev_arms.items():
    fixed = int(((pred == gold) & found & ~((base == gold) & found)).sum())
    broken = int(((base == gold) & found & ~((pred == gold) & found)).sum())
    diag[arm] = {"strict_hits": strict(pred), "changed": int((pred != base).sum()), "fixed": fixed, "broken": broken}
    print(f"  {arm:42s} dev strict {strict(pred)}（29e 2350）｜改判 {int((pred != base).sum())}，修正 {fixed}，弄錯 {broken}")
for share in (0.55, 0.6, 0.7, 0.75, 0.8):
    pred = base.clone()
    for i in F:
        first, second = int(TOP2["dev"][i, 0]), int(TOP2["dev"][i, 1])
        if float(r[i][second] / (r[i][first] + r[i][second])) >= share:
            pred[i] = second
    print(f"    （參考）門檻 {share}: dev strict {strict(pred)}")

best = json.loads((OUTPUT_DIR / "current_best.json").read_text(encoding="utf-8"))
bar = best["dev_strict"] + best["margin"]
primary_arm = "primary: second choice if share >= 0.65"
primary = diag[primary_arm]["strict_hits"]
upload = primary >= bar and not SMOKE
print(f"目前最佳：{best['submission']}（dev strict {best['dev_strict']}）→ 門檻 {bar}；本次 {primary}：", "達標" if upload else "未達標")

_, test_arms = arms("test")
tpred = test_arms[primary_arm]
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
