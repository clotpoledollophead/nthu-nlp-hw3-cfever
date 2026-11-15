# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission30c.ipynb: 30 + junk filter + 20c's two-score rule + a template-claim check.

Sub 30 (slot 5 = best CONDITIONAL score over an expanded pool) scored public 0.899 (28o 0.901, same labels). On test the
new slot 5 was junk for 312 / 1,091 changed template claims (date / year pages such as 2月26日#0, wiki markup "| -",
"請參看 ："; wrong disambiguation pages) and 111 / 1,057 real ones; 20c's first-round score, which guards against such
sentences, had been dropped (its rerankers' weights were never saved).
30c (predeclared):
  1. Retrain 20b's first-round LLM reranker with its exact recipe (same pairs, seed, LoRA, 1 epoch) and SAVE the adapter;
     score every slot-5 candidate (20c's pool + 30's new candidates) with it.
  2. Junk filter on all candidates: date / year pages (title like 2月26日, 1962年); fragments (starts with "|", "Category",
     contains "請參看", or fewer than 8 word characters); a disambiguated page "X_(Y)" whose Y does not appear in the
     claim, unless that page is already in slots 1-4.
  3. Two-score rule (as 20c): slot 5 = argmax of z(first-round LLM) + z(conditional) over non-junk candidates not in slots
     1-4 (z with dev-pool mean / std). Slots 1-4 = 20c's.
  4. Adopt only if ALL hold: (a) dev strict (29e labels) > 20c's; (b) on dev claims that look like test's template claims
     (gold proof includes line 0 or 1 of a page — lead-sentence facts), broken <= fixed; (c) label-free test check on
     template claims (id >= 32000): junk rate of the output slot 5 <= 20c's.
Labels are not changed. Writes bert_student_output/submission-30c.csv with 28o's labels (whether adopted or not) and
data/evidence_30c.json.
Run from the project root:  python analysis/notebook_builders/build_nb30c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission30c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb30.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb30.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
param = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and 'EXPERIMENT_TAG = "submission-30"' in "".join(c["source"]))
text = "".join(cells[param]["source"]).replace('EXPERIMENT_TAG = "submission-30"', 'EXPERIMENT_TAG = "submission-30c"')
cells[param]["source"] = text.splitlines(keepends=True)

NEW = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 30c：重新訓練第一輪 LLM re-ranker（20b 的設定）並存檔；垃圾句過濾；兩個分數（第一輪＋條件式）選第 5 句；模板類 claim 的檢查。
import csv
FIRST_ADAPTER = MODELS_DIR / "rerankers" / f"sub30c_round1_llm_lora_{train_fp}"
first_cache = SCORES_DIR / f"rerank_scores_sub30c_round1_{fingerprint(train_fp, sorted({(sp, n, p, s) for sp in expanded for n in range(len(expanded[sp])) for (p, s) in expanded[sp][n]}))}.json"
items30c = sorted({(sp, n, p, s) for sp in expanded for n in range(len(expanded[sp])) for (p, s) in expanded[sp][n]})
print("第 5 句候選（dev＋test）：", len(items30c))
if first_cache.exists():
    first_scores = json.loads(first_cache.read_text())
else:
    started = time.time()
    torch.manual_seed(RERANK_SEED)
    tok = AutoTokenizer.from_pretrained(LLM_RERANKER)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(LLM_RERANKER, dtype=torch.float32).to(device)
    answer_ids = torch.tensor([tok.encode(w, add_special_tokens=False)[0] for w in ("no", "yes")], device=device)
    if (FIRST_ADAPTER / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, FIRST_ADAPTER)
        print("載入已存的第一輪 adapter：", FIRST_ADAPTER)
    else:
        model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                                 target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
        trainable = [p for p in model.parameters() if p.requires_grad]
        encoded = encode_pairs(tok, pair_claims, pair_sentences)
        optimizer = torch.optim.AdamW(trainable, lr=RERANK_LR, weight_decay=0.01)
        batches = math.ceil(len(encoded) / RERANK_BATCH)
        total_updates = RERANK_EPOCHS * math.ceil(batches / RERANK_GRAD_ACCUM)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_updates), total_updates)
        order = list(range(len(encoded)))
        shuffle_rng = random.Random(RERANK_SEED)
        for epoch in range(RERANK_EPOCHS):
            model.train()
            shuffle_rng.shuffle(order)
            total_loss = 0.0
            optimizer.zero_grad()
            for step, start in enumerate(range(0, len(order), RERANK_BATCH), start=1):
                ids = order[start:start + RERANK_BATCH]
                input_ids, attention = collate([encoded[j] for j in ids], tok.pad_token_id)
                targets = torch.tensor([pair_labels[j] for j in ids], device=device)
                with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                    logits = no_yes_logits(model, input_ids, attention, answer_ids)
                loss = torch.nn.functional.cross_entropy(logits.float(), targets)
                (loss / RERANK_GRAD_ACCUM).backward()
                if step % RERANK_GRAD_ACCUM == 0 or step == batches:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step(); optimizer.zero_grad(); scheduler.step()
                total_loss += loss.item()
                if step % 1000 == 0:
                    print(f"  step {step}/{batches}, loss {total_loss / step:.4f}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        FIRST_ADAPTER.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(FIRST_ADAPTER)
        print("已儲存第一輪 adapter：", FIRST_ADAPTER, flush=True)
    model.eval()
    claims_of = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
    encoded = encode_pairs(tok, [claims_of[sp][n] for sp, n, _, _ in items30c], [sentence_text(p, s) for _, _, p, s in items30c])
    order = sorted(range(len(encoded)), key=lambda j: len(encoded[j]))
    first_scores = [0.0] * len(encoded)
    with torch.no_grad(), torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
        for start in range(0, len(order), SCORE_BATCH):
            ids = order[start:start + SCORE_BATCH]
            input_ids, attention = collate([encoded[j] for j in ids], tok.pad_token_id)
            logits = no_yes_logits(model, input_ids, attention, answer_ids).float().cpu()
            for j, v in zip(ids, (logits[:, 1] - logits[:, 0]).tolist()):
                first_scores[j] = v
            if (start // SCORE_BATCH) % 2000 == 0:
                print(f"  評分 {start + len(ids)}/{len(order)}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
    first_cache.write_text(json.dumps(first_scores))
    del model
    torch.cuda.empty_cache()
    print(f"第一輪重新訓練＋評分：{(time.time() - started) / 60:.1f} 分鐘")
first30c = {}
for (sp, n, p, s), v in zip(items30c, first_scores):
    first30c[(sp, n, p, s)] = v
# 舊候選句：新訓練的第一輪分數與 20b 快取分數的相關（重新訓練是否接近原本）
old_pairs = [(first30c[("dev", n, p, s)], llm["dev"][kind][n][(p, s)]) for kind in ("own", "hop") for n in range(len(pool["dev"][kind]))
             for (p, s) in pool["dev"][kind][n] if ("dev", n, p, s) in first30c and (p, s) in llm["dev"][kind][n]]
print("重新訓練的第一輪分數與 20b 原本分數的相關（dev 舊候選句）：", round(float(np.corrcoef(*zip(*old_pairs))[0, 1]), 3), "；配對數", len(old_pairs))

claims_of = {"dev": list(dev_df["claim"]), "test": list(test_df["claim"])}
DATE_PAGE = re.compile(r"^(前)?\d+(年代?|年|月\d+日)$|^\d+月\d+日$")
def is_junk(sp, n, p, s, keep_pages):
    t = page_sentences.get(p, {}).get(s, "").strip()
    if DATE_PAGE.match(p):
        return True
    if t.startswith("|") or t.startswith("Category") or "請參看" in t or len(re.sub(r"\W", "", t)) < 8:
        return True
    m = re.match(r"^(.*)_\((.*)\)$", p)
    if m and p not in keep_pages and m.group(2).replace("_", "") not in claims_of[sp][n]:
        return True
    return False

def z_stats(values):
    a = np.array(values); return float(a.mean()), float(a.std())
dev_first = [first30c[("dev", n, p, s)] for n in range(len(expanded["dev"])) for (p, s) in expanded["dev"][n]]
dev_cond = [v for n in range(len(expanded["dev"])) for v in expanded["dev"][n].values()]
fs, cs = z_stats(dev_first), z_stats(dev_cond)

def select30c(sp):
    out = []
    for n, ev in enumerate(final20c[sp]):
        keep = list(ev[:4])
        keep_pages = {p for p, _ in keep}
        best = None
        for (p, s), c in expanded[sp][n].items():
            if (p, s) in keep or is_junk(sp, n, p, s, keep_pages):
                continue
            v = (first30c[(sp, n, p, s)] - fs[0]) / fs[1] + (c - cs[0]) / cs[1]
            if best is None or v > best[0]:
                best = (v, (p, s))
        out.append([list(k) for k in keep] + ([list(best[1])] if best else [list(ev[4])] if len(ev) > 4 else []))
    return out
sel = {sp: select30c(sp) for sp in ("dev", "test")}

dev_pred = json.loads((OUTPUT_DIR / "data/dev_predictions_29e.json").read_text(encoding="utf-8"))["pred"]
def strict_list(evs):
    res = []
    for n, row in enumerate(dev_df.itertuples()):
        gold = row.label.upper()
        ok = gold == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in g} <= set(map(tuple, evs[n][:5])) for g in row.evidence)
        res.append(ok and dev_pred[n].upper() == gold)
    return res
base_s = strict_list([[list(e) for e in x] for x in final20c["dev"]])
new_s = strict_list(sel["dev"])
fixed = [n for n in range(len(base_s)) if new_s[n] and not base_s[n]]
broken = [n for n in range(len(base_s)) if base_s[n] and not new_s[n]]
lead_like = [any(any(a[3] in (0, 1) for a in g) for g in row.evidence) if row.label.upper() != "NOT ENOUGH INFO" else False
             for row in dev_df.itertuples()]
lf, lb = sum(lead_like[n] for n in fixed), sum(lead_like[n] for n in broken)
print(f"dev strict（29e 的標籤）：20c {sum(base_s)} → 30c {sum(new_s)}（救回 {len(fixed)}、失去 {len(broken)}）")
print(f"模板類 dev 子集（標準證明含頁面第 0 或 1 行，{sum(lead_like)} 題）：救回 {lf}、失去 {lb}")

test_ids = list(test_df["id"])
o28 = {r["id"]: r for r in csv.DictReader((OUTPUT_DIR / "past_submissions/submission-28o/submission-28o.csv").open(encoding="utf-8"))}
def template_junk(evs):
    rows = [n for n, i in enumerate(test_ids) if i >= 32000 and o28[str(i)]["predicted_label"].upper() != "NOT ENOUGH INFO" and len(evs[n]) >= 5]
    junk = sum(is_junk("test", n, evs[n][4][0], evs[n][4][1], {p for p, _ in evs[n][:4]}) for n in rows)
    return junk, len(rows)
j_old, nrows = template_junk([[list(e) for e in x] for x in final20c["test"]])
j_new, _ = template_junk(sel["test"])
changed_t = sum(1 for n, i in enumerate(test_ids) if i >= 32000 and sel["test"][n] != [list(e) for e in final20c["test"][n]]
                and o28[str(i)]["predicted_label"].upper() != "NOT ENOUGH INFO")
print(f"test 模板類 claim（無標籤檢查）：第 5 句是垃圾句 20c {j_old}/{nrows} → 30c {j_new}/{nrows}；第 5 句改變 {changed_t} 題")
adopt = sum(new_s) > sum(base_s) and lb <= lf and j_new <= j_old
print("採用條件：dev 進步", sum(new_s) > sum(base_s), "｜模板類 dev 子集 失去 ≤ 救回", lb <= lf, "｜test 模板類垃圾句沒有增加", j_new <= j_old,
      "→", "採用" if adopt else "不採用")
(OUTPUT_DIR / "data/evidence_30c.json").write_text(json.dumps({"dev_ids": list(dev_df["id"]), "test_ids": test_ids,
    "dev_evidence": sel["dev"], "test_evidence": sel["test"], "adopt": adopt,
    "dev": {"base": sum(base_s), "new": sum(new_s), "fixed": len(fixed), "broken": len(broken), "lead_fixed": lf, "lead_broken": lb},
    "test_template_junk": [j_old, j_new, nrows]}, ensure_ascii=False), encoding="utf-8")
with (OUTPUT_DIR / "submission-30c.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "predicted_label", "predicted_evidence"])
    for n, i in enumerate(test_ids):
        lab = o28[str(i)]["predicted_label"]
        w.writerow([i, lab, json.dumps([] if lab.upper() == "NOT ENOUGH INFO" else sel["test"][n][:5], ensure_ascii=False)])
print("寫出 submission-30c.csv（28o 的標籤）")
'''
cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": NEW.strip("\n").splitlines(keepends=True)})
cells[0]["source"] = """# CFEVER：Submission 30c — 30＋垃圾句過濾＋20c 的兩個分數＋模板類 claim 的檢查

30（只用條件式分數選第 5 句）public 0.899：test 中改變第 5 句的模板類 claim 有 312／1,091 題換成垃圾句（日期頁、維基標記、錯的消歧義頁）。
30c（事先固定）：重新訓練並存下 20b 的第一輪 LLM re-ranker；過濾垃圾句；第 5 句＝z(第一輪)＋z(條件式) 最高者；
只有在 dev 進步、模板類 dev 子集沒有變差、且 test 模板類的垃圾句沒有增加時才採用。標籤不變。
""".splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook | {"cells": cells}, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
