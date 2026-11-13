# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission22c.ipynb.

Submission 22c targets the two largest dev failure buckets of 20f/22 (666 strict misses):
  - 197 claims are SUPPORTS/REFUTES with the complete gold evidence in the top 5, yet predicted NEI;
  - 292 claims are confused between REFUTES and NEI (169 REFUTES->NEI, 123 NEI->REFUTES).
Two new groups, added to 22's final (encoder + L + M + chosen variant + P):
  - S (inference only): per-sentence verification then aggregation (KGAT, Liu et al. ACL 2020; HESM, Subramanian &
    Lee EMNLP 2020). M's saved adapters (20d) judge each top-5 sentence of 20c's evidence on its own; per claim
    S = normalise(max P(sup), max P(ref), min P(NEI)), so one decisive sentence is not diluted by distractors.
  - X (trained): CrossAug-style evidence-side REFUTES (Lee et al. 2021). For SUPPORTS claims that share a number
    with their gold evidence, the number is changed in the evidence (claim unchanged) -> REFUTES; half of the
    claim-side synthetic REFUTES in N's data are replaced by these, so class counts are unchanged. Same recipe as P
    (22's choice), new seed 2035.
Final (predeclared): 22's final + X + S. Upload rule: dynamic (current_best.json + 15).
Code cells come from the 22 builder's output (built to a temp file) with checked string edits.
Run from the project root:  python analysis/notebook_builders/build_nb22c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission22c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb22.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb22.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    src = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, PARTIAL_CELL, CHOICE_CELL, LLM_CELL, M_CELL, EVAL_CELL, CSV_CELL = src


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-22"', 'EXPERIMENT_TAG = "submission-22c"')
PARAM_CELL = swap(PARAM_CELL, 'P_PREFIX, P_SEED = "sub22", 2034  # P 組（本次）：選出的訓練方式＋新的 seed',
                  'P_PREFIX, P_SEED = "sub22", 2034  # P 組（submission 22）：讀取快取\n'
                  'X_PREFIX, X_SEED = "sub22c", 2035  # X 組（本次）：選出的訓練方式＋「改證據」的 refutes＋新的 seed\n'
                  'EVSIDE_FRACTION = 0.5             # 事先固定：N 組資料中合成的 refutes（改 claim）有一半換成「改證據」的 refutes\n'
                  'S_PREFIX = "sub22cS"              # S 組（本次）：M 組 adapter 逐句推論\n'
                  'S_LIMIT = None                    # 逐句推論的題數上限（None＝全部）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB22_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB22C_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22-smoke", "sub22smokeN", "sub22smoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX, P_PREFIX = 240, "submission-22c-smoke", "sub22csmokeN", "sub22csmokeP"\n'
                  '    X_PREFIX, S_PREFIX, S_LIMIT = "sub22csmoke", "sub22csmokeS", 60   # S 組只逐句推論前 60 題，其餘用 M 組的機率')

# ---- X group's training data (new cell after the partial-NEI cell) ----
XDATA_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# X 組的訓練資料：CrossAug（Lee et al., 2021）式的「改證據」refutes。
# supports 的 claim 若有一個數字也出現在標準證據句中：claim 不變、把證據中的這個數字改掉 → refutes。
# 與原本的（claim, 原證據）→ supports 形成對照組，模型必須比對證據與 claim，而不是只看 claim 的字面。
def build_context_override(evidence, override):
    """與 build_context 相同，但 override 中的 (頁面, 句子編號) 換成指定的文字。"""
    parts = []
    for page in dict.fromkeys(page for page, _ in evidence):
        sentence_ids = sorted(sid for p, sid in evidence if p == page)
        parts.append(base_title(page) + "：" + " ".join(override.get((page, sid), page_sentences[page][sid]) for sid in sentence_ids))
    return " ".join(parts)

def evidence_side_refutes(data, ranked_list, rng):
    """回傳 [(claim, 改過的證據 context, 原數字, 新數字)]；數字的改法與 perturb_number 相同。"""
    data = data.reset_index(drop=True)
    examples = []
    for i, row in enumerate(data.itertuples()):
        if row.label.upper() != "SUPPORTS":
            continue
        group = find_gold_group(row)
        if group is None:
            continue
        titles = "".join(item[2] for item in group)
        gold_texts = [page_sentences[item[2]][item[3]] for item in group]
        numbers = [x for x in dict.fromkeys(m.group() for m in re.finditer(r"\d+", row.claim))
                   if x not in titles and len(x) <= 9 and any(re.search(rf"(?<!\d){x}(?!\d)", t) for t in gold_texts)]
        if not numbers:
            continue
        x = rng.choice(numbers)
        value = int(x)
        if 1000 <= value <= 2100 and len(x) == 4:       # 年份
            new_value = value + rng.choice([-1, 1]) * rng.randint(1, 30)
        else:
            delta = max(1, int(value * rng.uniform(0.2, 0.6)))
            new_value = value + delta if value < 2 or rng.random() < 0.5 else value - delta
        if new_value == value or new_value < 0:
            continue
        evidence = gold_first_evidence(group, ranked_list[i])
        pattern = re.compile(rf"(?<!\d){x}(?!\d)")
        texts = {(p, s): page_sentences[p][s] for p, s in evidence}
        override = {k: pattern.sub(str(new_value), t) for k, t in texts.items()}   # 前 5 句中所有出現的地方都改掉
        if all(override[k] == texts[k] for k in texts):
            continue   # 這個數字所在的標準證據句不在前 5 句
        examples.append((row.claim, build_context_override(evidence, override), x, str(new_value)))
    return examples

xrng = random.Random(SEED + 2)   # 獨立的亂數
evidence_side = evidence_side_refutes(train_df, train_ranked, xrng)
train_claim_set = set(train_df["claim"])
refutes_id = label_to_id["REFUTES"]
synthetic = [j for j, (c, t) in enumerate(zip(nei_claims, nei_targets)) if t == refutes_id and c not in train_claim_set]   # 改 claim 的合成 refutes
k = min(len(evidence_side), int(len(synthetic) * EVSIDE_FRACTION))
drop = set(xrng.sample(synthetic, k))
picked = xrng.sample(evidence_side, k)
keep = [j for j in range(len(nei_claims)) if j not in drop]
x_claims = [nei_claims[j] for j in keep] + [c for c, _, _, _ in picked]
x_contexts = [nei_contexts[j] for j in keep] + [x for _, x, _, _ in picked]
x_targets = [nei_targets[j] for j in keep] + [refutes_id] * k
assert len(x_claims) == len(nei_claims) and collections.Counter(x_targets) == collections.Counter(nei_targets)
print(f"可用的「改證據」refutes：{len(evidence_side)} 筆；N 組資料中改 claim 的合成 refutes：{len(synthetic)} 筆 → 換掉 {k} 筆")
print("X 組訓練筆數：", len(x_claims), collections.Counter(labels[t] for t in x_targets))
for claim, context, old, new in picked[:3]:
    print("  ", claim, f"｜證據中 {old} → {new}：", context[:120], "…")
'''

# ---- LLM cell: P from cache, X new ----
LLM_CELL = swap(LLM_CELL,
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # 本次',
                'LLM_RUNS.append(("P", CHOSEN_RECIPE, P_PREFIX, P_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS))   # submission 22（讀取快取）\n'
                'LLM_RUNS.append(("X", CHOSEN_RECIPE, X_PREFIX, X_SEED, x_claims, x_contexts, x_targets, inference_fingerprint_20c, N_INPUTS[:2]))   # 本次（只在 20c 證據上推論）')
LLM_CELL = swap(LLM_CELL, 'assert SMOKE or run_group == "P", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c"',
                'assert SMOKE or run_group == "X", f"{run_group} 組 {model_name} 沒有機率快取：請先完成 submission 20e／21b／21c／22"')

# ---- S group: per-sentence inference with M's adapters (new cell after the M cell) ----
S_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# S 組：逐句驗證再彙整（KGAT，Liu et al. 2020；HESM，Subramanian & Lee 2020 的想法）。
# M 組（submission 20d）的 LoRA adapter 對 20c 證據的前 5 句「每一句單獨」判斷；每題取 max P(supports)、max P(refutes)、
# min P(NEI) 後重新正規化：只要有一句明確支持或反駁，就不會被其他不相關的句子稀釋成 NEI。
# 事先固定只用 M 組：它的訓練資料沒有「部分證據 → NEI」，單句輸入時較不會一律判成 NEI。不訓練。
def per_sentence_inputs(data, evidence_list, limit=None):
    claims, contexts, owner = [], [], []
    for i, (claim, evidence) in enumerate(zip(data["claim"], evidence_list)):
        if limit is not None and i >= limit:
            break
        for e in evidence[:EVIDENCE_TOP_K]:
            claims.append(claim); contexts.append(build_context([e])); owner.append(i)
    return claims, contexts, owner

def aggregate(sentence_probs, owner, fallback):
    """每題：max P(supports)、max P(refutes)、min P(NEI)，重新正規化；沒有證據句的題目用 fallback（M 組整段證據的機率）。"""
    owner = torch.tensor(owner, dtype=torch.long)
    n = fallback.shape[0]
    sup = torch.full((n,), -1.0).scatter_reduce(0, owner, sentence_probs[:, 0], "amax")
    ref = torch.full((n,), -1.0).scatter_reduce(0, owner, sentence_probs[:, 1], "amax")
    nei = torch.full((n,), 2.0).scatter_reduce(0, owner, sentence_probs[:, 2], "amin")
    has = torch.zeros(n, dtype=torch.bool)
    has[owner] = True
    agg = torch.stack([sup, ref, nei], dim=1)
    out = fallback.clone()
    out[has] = (agg / agg.sum(dim=1, keepdim=True))[has]
    return out

S_INPUTS = {"dev": per_sentence_inputs(dev_df, dev_evidence_20c, S_LIMIT), "test": per_sentence_inputs(test_df, test_evidence_20c, S_LIMIT)}
s_fp = fingerprint("per-sentence", "max-sup max-ref min-nei", {split: v[:2] for split, v in S_INPUTS.items()})
print("逐句推論的筆數：", {split: len(v[0]) for split, v in S_INPUTS.items()})
s_probs = {}
for model_name, _ in LLM_MEMBERS:
    short_name = model_name.split("/")[-1]
    adapters = sorted(glob.glob(str(CLASSIFIER_DIR / f"sub20d_{short_name}_lora_*")))
    assert len(adapters) == 1, adapters
    adapter_dir = Path(adapters[0])
    cache_path = PROBS_DIR / f"cls_probs_{S_PREFIX}_{short_name}_{fingerprint(adapter_dir.name, s_fp)}.pt"
    if cache_path.exists():
        raw = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取 fingerprint 相同的逐句機率：", cache_path.name)
    else:
        started = time.time()
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
        model = PeftModel.from_pretrained(model, adapter_dir)
        answer_ids = torch.tensor([tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"], device=device)
        raw = {split: predict_llm(model, tok, encode_prompts(tok, claims, contexts), answer_ids)
               for split, (claims, contexts, _) in S_INPUTS.items()}
        temporary = cache_path.with_suffix(".tmp")
        torch.save(raw, temporary)
        os.replace(temporary, cache_path)
        print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    s_probs[model_name] = {split: aggregate(raw[split], S_INPUTS[split][2], m_probs[model_name][split]) for split in ("dev", "test")}
    m_pred, s_pred = m_probs[model_name]["dev"].argmax(1), s_probs[model_name]["dev"].argmax(1)
    print(f"S 組 {model_name}：dev Accuracy {(s_pred == gold_ids).float().mean().item():.4f}"
          f"（M 組整段證據 {(m_pred == gold_ids).float().mean().item():.4f}）；與 M 組預測不同 {(s_pred != m_pred).sum().item()} 題；"
          f"M 判 NEI、S 不判 NEI {((m_pred == 2) & (s_pred != 2)).sum().item()} 題")
'''

# ---- evaluation: 22's final + X + S ----
EVAL_CELL = swap(EVAL_CELL, '"M": m_probs, **run_probs}', '"M": m_probs, "S": s_probs, **run_probs}')
EVAL_CELL = swap(EVAL_CELL, 'PRIMARY = f"submission 22（本次，{ENCODER}＋L＋M＋{V}＋P）"',
                 'SUB22 = f"submission 22（{ENCODER}＋L＋M＋{V}＋P）"\n'
                 'BASE = ENCODER + "LM" + V + "P"\n'
                 'PRIMARY = f"submission 22c（本次，{ENCODER}＋L＋M＋{V}＋P＋X＋S）"')
start, end = EVAL_CELL.index("arms = {REF20E:"), EVAL_CELL.index("hits = {}")
EVAL_CELL = EVAL_CELL[:start] + '''arms = {REF20E: "ABLMN", SUB22: BASE, PRIMARY: BASE + "XS",
        "22＋X（不含 S）": BASE + "X", "22＋S（不含 X）": BASE + "S", "X 單獨": "X", "P 單獨": "P", "S 單獨": "S", "M 單獨": "M"}
''' + EVAL_CELL[end:]
EVAL_CELL = swap(EVAL_CELL, 'for g in ("P", V):', 'for g in ("X", "P", "S", "M", V):')
EVAL_CELL = swap(EVAL_CELL,
                 '''                                     for i, l in enumerate(labels)}}''',
                 '''                                     for i, l in enumerate(labels)},
                 # 失誤的類型（與 20f 的錯誤分析相同的分法）
                 "verifiable_complete_to_nei": int(((gold_ids != 2) & evidence_found & (pred == 2)).sum()),
                 "refutes_to_nei": int(((gold_ids == 1) & (pred == 2)).sum()),
                 "nei_to_refutes": int(((gold_ids == 2) & (pred == 1)).sum()), "nei_to_supports": int(((gold_ids == 2) & (pred == 0)).sum()),
                 "supports_refutes_swaps": int((((gold_ids == 0) & (pred == 1)) | ((gold_ids == 1) & (pred == 0))).sum())}''')
EVAL_CELL = swap(EVAL_CELL, '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"',
                 '    assert metrics[REF20E]["strict_hits"] == 2330, "submission 20e 應為 2330 題"\n'
                 '    sub22_diag = json.loads(find_output("submission-22-dev-diagnostics.json").read_text(encoding="utf-8"))\n'
                 '    sub22_key = next(k for k in sub22_diag if k.startswith("submission 22（本次"))\n'
                 '    assert sub22_diag[sub22_key]["strict_hits"] == metrics[SUB22]["strict_hits"], "無法重現 submission 22 的結果"')
EVAL_CELL = swap(EVAL_CELL, "print(f\"{name}: Accuracy {m['accuracy']:.4f}",
                 "print(f\"{name}: 判 NEI 但證據完整 {m['verifiable_complete_to_nei']}、refutes→NEI {m['refutes_to_nei']}、NEI→refutes {m['nei_to_refutes']}\")\n"
                 "    print(f\"{name}: Accuracy {m['accuracy']:.4f}")

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 22c — 逐句驗證（S 組）＋「改證據」的 refutes（X 組）

**錯誤分析**（20f／22 在 dev 上漏掉的 666 題 strict）：

| 失誤 | 題數 |
|---|---|
| 標準是 supports／refutes、**前 5 句已含完整證據**，卻判成 NEI | 197 |
| 標準是 NEI，判成 refutes（123）或 supports（66） | 189 |
| supports 與 refutes 互換 | 150 |
| 標籤對、證據不完整 | 75 |
| 判成 NEI、證據也不完整 | 55 |

最大的兩類都在「證據夠不夠」的邊界上：證據已經在前 5 句，模型仍判 NEI；refutes 與 NEI 互相混淆（169＋123 題）。

本次（皆事先固定）：

1. **S 組（只推論）**：逐句驗證再彙整（KGAT，Liu et al., ACL 2020；HESM，Subramanian & Lee, EMNLP 2020）。
   M 組（submission 20d）的 LoRA adapter 對前 5 句「每一句單獨」判斷，每題取 max P(supports)、max P(refutes)、min P(NEI) 後正規化：
   只要一句明確支持或反駁，就不會被其他不相關的句子稀釋成 NEI。
2. **X 組（新訓練）**：CrossAug（Lee et al., 2021）式的「改證據」refutes：supports 的 claim 若有數字也出現在標準證據中，
   claim 不變、把證據中的數字改掉 → refutes，與原本的 supports 形成對照組。N 組資料中「改 claim」的合成 refutes 有一半換成這種，
   各類筆數不變。訓練方式與 P 組相同（submission 22 選出的方式），新的 seed 2035。
3. **最終預測**：submission 22 的最終預測（encoder 組＋L＋M＋選出的組＋P）＋X＋S。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。達標時本次成為新的目前最佳。
""")
md("""
## 1. 套件與參數

**必須先完成 submission 22**（讀取它的 P 組快取與 diagnostics）。單張 24 GB GPU；X 組兩個模型依序訓練約 2.5 小時，S 組逐句推論約 30 分鐘。
`SUB22C_SMOKE=1` 是快速測試（N、P、X 組只用 240 筆訓練資料；S 組只逐句推論前 60 題）。
""")
code(PARAM_CELL)
md("## 2. 資料、排序與證據")
code(DATA_CELL)
md("## 3. 訓練資料（與 submission 20e 相同）＋X 組的「改證據」refutes")
code(RECIPE_CELL)
code(PARTIAL_CELL)
code(XDATA_CELL)
md("## 4. 事先固定的選擇（與 submission 22 相同）")
code(CHOICE_CELL)
md("## 5. Mini LLM 分類器：X 組新訓練；L、N、R、H、P 讀取快取；M 組；S 組逐句推論")
code(LLM_CELL)
code(M_CELL)
code(S_CELL)
md("## 6. 彙整與驗證")
code(EVAL_CELL)
md("## 7. 產生 submission.csv")
code(CSV_CELL)
md("""
# Report — Submission 22c

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22 的組合，加上逐句驗證再彙整的 S 組（M 組 adapter，不訓練）與以「改證據」refutes 訓練的 X 組，證據沿用 submission 20c。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Liu et al., *Fine-grained Fact Verification with Kernel Graph Attention Network*, ACL 2020；Subramanian & Lee, *Hierarchical Evidence Set Modeling for Automated Fact Extraction and Verification*, EMNLP 2020（逐句驗證再彙整）。
- Lee et al., *CrossAug: A Contrastive Data Augmentation Method for Debiasing Fact Verification Models*, CIKM 2021（改證據的對照資料增強）。
- Wang, Aitchison & Rudolph, *LoRA ensembles for large language model fine-tuning*, arXiv:2310.00035；Hu et al., *LoRA*, ICLR 2022；Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
