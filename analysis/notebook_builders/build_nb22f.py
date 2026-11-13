# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission22f.ipynb.

Submission 22f: evidence-order averaging (permutation self-consistency, Tang et al., NAACL 2024) for the strong
members already in the ensemble. No training. Every LLM member of 22d's final whose adapter is saved (M = 20d,
H = 21c, P = 22, X = 22c) is re-run with the evidence pages in PERM_COUNT other orders (reversed; one seeded shuffle);
sentences inside a page keep their order. Claims whose context does not change (one page) reuse the original
probabilities. Each member's probabilities are averaged over the original order and the new orders.
Predeclared rule (written before 22c and 22d reported):
  - Base = 22d's final (reproduced from 22d's diagnostics).
  - Final = base with each of M, H, P, X replaced by its order-averaged version. L (no saved adapter), the encoders
    and per-sentence groups are unchanged. Upload rule: dynamic (current_best.json + 15).
Part 1 (GPU) waits for 22d, then computes and caches the permuted predictions (checking each reloaded adapter
against its own cache). Part 2 (CPU) is 22d's combination code with the averaged groups.
SUB22F_TEST=1 runs a quick check without 22d (base = 22, first 40 claims only, separate cache prefix).
  python analysis/notebook_builders/build_nb22f.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission22f.ipynb")


def cells_of(builder):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nb.ipynb"
        subprocess.run([sys.executable, f"analysis/notebook_builders/{builder}", "--force", "--out", str(path)], check=True,
                       stdout=subprocess.DEVNULL)
        return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


C_PARAM, C_DATA, _, _, _, _, C_LLM, _, _, _, _ = cells_of("build_nb22c.py")
D_PARAM, D_DATA, D_EVAL, D_CSV = cells_of("build_nb22d.py")

# ---- part 1 ----
C_PARAM = swap(C_PARAM, 'EXPERIMENT_TAG = "submission-22c"', 'EXPERIMENT_TAG = "submission-22f"')
C_PARAM += r'''

TEST = os.environ.get("SUB22F_TEST") == "1"   # 快速檢查：不等 22d（基礎＝22）、只處理前 40 題、另外的快取前綴
PERM_COUNT = 2                                 # 事先固定：另外兩種頁面順序（反轉；一個固定 seed 的隨機順序）
PERM_PREFIX = "sub22ftest" if TEST else "sub22fperm"
PERM_LIMIT = 40 if TEST else None
while not TEST and find_output("submission-22d-dev-diagnostics.json") is None:
    print("等待 submission 22d 完成…", flush=True)
    time.sleep(300)
'''
HELPERS = C_LLM[:C_LLM.index("gold_ids = torch.tensor(")]

PERM_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 頁面順序的 permutation self-consistency（Tang et al., NAACL 2024）：同一個 adapter 在不同的證據頁面順序下推論後平均，
# 抵消位置偏差。只換頁面的順序，同一頁的句子仍依原本的句子編號排列。只有一頁的題目 context 不變，沿用原本的機率。
PERM_SOURCES = {"M": "sub20d", "H": "sub21c", "P": "sub22", "X": "sub22c"}     # LoRA adapter 的資料夾前綴
FULL_CACHE = {"M": "sub20dx20c", "H": "sub21c", "P": "sub22", "X": "sub22c"}   # 原本順序（20c 證據）的機率快取
final_groups = "aLMHP" if TEST else json.loads(find_output("submission-22d-dev-diagnostics.json").read_text(encoding="utf-8"))["final_groups"]
perm_groups = [g for g in PERM_SOURCES if g in final_groups]
print("基礎組合：", final_groups, "→ 重新排序推論的組：", perm_groups)

def reorder(evidence, k, i):
    pages = list(dict.fromkeys(page for page, _ in evidence))
    if k == 0:
        order = pages[::-1]
    else:
        order = pages[:]
        random.Random(f"{SEED}-{k}-{i}").shuffle(order)
    return [e for page in order for e in evidence if e[0] == page]

BASE_CONTEXTS = {"dev": dev_contexts_20c, "test": test_contexts_20c}
CLAIMS = {"dev": dev_df["claim"].tolist(), "test": test_df["claim"].tolist()}
PERM_INPUTS = {split: [[build_context(reorder(ev, k, i)) for i, ev in enumerate(evs)] for k in range(PERM_COUNT)]
               for split, evs in (("dev", dev_evidence_20c), ("test", test_evidence_20c))}
changed = {split: [[j for j, (a, b) in enumerate(zip(contexts, BASE_CONTEXTS[split])) if a != b and (PERM_LIMIT is None or j < PERM_LIMIT)]
                   for contexts in PERM_INPUTS[split]] for split in PERM_INPUTS}
perm_fp = fingerprint("page-order permutations", PERM_COUNT, PERM_LIMIT, PERM_INPUTS)
print("context 改變的題數：", {split: [len(idx) for idx in v] for split, v in changed.items()})

for g in perm_groups:
    for model_name, _ in LLM_MEMBERS:
        short_name = model_name.split("/")[-1]
        adapters = sorted(glob.glob(str(CLASSIFIER_DIR / f"{PERM_SOURCES[g]}_{short_name}_lora_*")))
        assert len(adapters) == 1, adapters
        adapter_dir = Path(adapters[0])
        cache_path = PROBS_DIR / f"cls_probs_{PERM_PREFIX}{g}_{short_name}_{fingerprint(adapter_dir.name, perm_fp)}.pt"
        if cache_path.exists():
            print("讀取 fingerprint 相同的機率：", cache_path.name)
            continue
        started = time.time()
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
        if g != "M":   # H、P、X 都是可訓練分類層（H 方式）：先掛上 cls_head，權重由 adapter 載入
            model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)
        model = PeftModel.from_pretrained(model, adapter_dir)
        answer_ids = torch.tensor([tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"], device=device)
        full = glob.glob(str(PROBS_DIR / f"cls_probs_{FULL_CACHE[g]}_{short_name}_*.pt"))
        assert len(full) == 1, full
        base = torch.load(full[0], map_location="cpu", weights_only=True)
        check = predict_llm(model, tok, encode_prompts(tok, CLAIMS["dev"][:300], dev_contexts_20c[:300]), answer_ids)
        agree = (check.argmax(1) == base["dev"][:300].argmax(1)).float().mean().item()
        print(f"{g} 組 {model_name}：重新載入的 adapter 與原本的快取相同 {agree:.4f}", flush=True)
        assert agree > 0.99, f"{g} 組 {model_name}：重新載入的 adapter 與快取只有 {agree:.4f} 相同"
        out = {}
        for split in ("dev", "test"):
            out[split] = []
            for k in range(PERM_COUNT):
                idx = changed[split][k]
                probs = base[split].clone()
                if idx:
                    probs[idx] = predict_llm(model, tok, encode_prompts(tok, [CLAIMS[split][j] for j in idx],
                                                                        [PERM_INPUTS[split][k][j] for j in idx]), answer_ids)
                out[split].append(probs)
        temporary = cache_path.with_suffix(".tmp")
        torch.save(out, temporary)
        os.replace(temporary, cache_path)
        flips = (out["dev"][0].argmax(1) != base["dev"].argmax(1)).sum().item()
        print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘；反轉順序時 dev 預測改變 {flips} 題", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
'''

# ---- part 2: 22d's combination code with the averaged groups ----
D_PARAM = swap(D_PARAM, 'EXPERIMENT_TAG = "submission-22d"', 'EXPERIMENT_TAG = "submission-22f"')
D_PARAM = swap(D_PARAM, 'NO_WAIT = os.environ.get("SUB22D_NO_WAIT") == "1"', 'NO_WAIT = TEST')
D_PARAM = swap(D_PARAM, 'for tag in ("22b", "22c"):', 'for tag in ("22b", "22c", "22d"):')
D_DATA += r'''

# 頁面順序平均：M、H、P、X 組換成「原本順序＋PERM_COUNT 種新順序」的平均（小寫字母 m、h、p、x）。
PERM_OF = {"M": "m", "H": "h", "P": "p", "X": "x"}
for g, averaged in PERM_OF.items():
    if g not in perm_groups or g not in group_probs:
        continue
    raw_perm = load_group(f"{PERM_PREFIX}{g}", QWEN)
    assert raw_perm is not None, f"找不到 {g} 組重新排序的機率：請先執行第一部分"
    group_probs[averaged] = {short: {split: torch.stack([group_probs[g][short][split]] + list(raw_perm[short][split])).mean(0)
                                     for split in ("dev", "test")} for short in QWEN}
print("頁面順序平均的組：", [PERM_OF[g] for g in perm_groups])
'''
start, end = D_EVAL.index("# 2) 事先固定的選擇"), D_EVAL.index("final_dev = group_mean(FINAL")
D_EVAL = D_EVAL[:start] + r'''# 2) 事先固定：基礎＝22d 的最終組合（重現其分數）；其中的 M、H、P、X 換成頁面順序平均的版本。
if TEST:
    base_groups, base_reported = BASE, sub22_strict
else:
    diag22d = read_diag("22d")
    base_groups, base_reported = diag22d["final_groups"], diag22d["final"]["strict_hits"]
assert strict(base_groups) == base_reported, "無法重現 submission 22d 的結果"
FINAL = "".join(PERM_OF.get(g, g) if g in perm_groups else g for g in base_groups)
selected = "" if FINAL == base_groups else "perm"
print(f"基礎（22d）{base_groups}：{base_reported} → 最終組合 {FINAL}")
metrics = {"sub22_strict": sub22_strict, "base_groups": base_groups, "base_strict": base_reported, "perm_count": PERM_COUNT,
           "final_groups": FINAL, "selected": selected, "reference_subsets": {}}
refs = [base_groups, FINAL] + [base_groups.replace(g, PERM_OF[g]) for g in perm_groups] + [PERM_OF[g] for g in perm_groups] + perm_groups
for groups in dict.fromkeys(refs):
    metrics["reference_subsets"][groups] = value = strict(groups)
    print(f"  參考 {groups:10s} strict {value}")

''' + D_EVAL[end:]
D_CSV = swap(D_CSV, 'output = OUTPUT_DIR / (f"{EXPERIMENT_TAG}-nowait-test.csv" if NO_WAIT else f"{EXPERIMENT_TAG}.csv")',
             'output = OUTPUT_DIR / (f"{EXPERIMENT_TAG}-test-run.csv" if NO_WAIT else f"{EXPERIMENT_TAG}.csv")')
D_CSV = swap(D_CSV, 'diag_name = f"{EXPERIMENT_TAG}-nowait-test-dev-diagnostics.json" if NO_WAIT else f"{EXPERIMENT_TAG}-dev-diagnostics.json"',
             'diag_name = f"{EXPERIMENT_TAG}-test-run-dev-diagnostics.json" if NO_WAIT else f"{EXPERIMENT_TAG}-dev-diagnostics.json"')

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 22f — 證據頁面順序平均（permutation self-consistency）

22b 到 22e 的經驗：加入比現有成員弱的新成員（其他家族、改證據的資料、逐句推論）會稀釋強的成員。
本次不加入新成員，而是讓已經在組合中的強成員對證據順序不那麼敏感：*Found in the Middle: Permutation Self-Consistency*
（Tang et al., NAACL 2024）把輸入項目的順序打亂多次再彙整，各順序的位置偏差不同，平均後互相抵消。

**事先固定的規則**（在 22c、22d 回報之前寫下）：

1. 基礎＝submission 22d 的最終組合（先重現它的分數）。
2. 其中有存下 LoRA adapter 的 LLM 組（M、H、P、X）各自在另外兩種證據頁面順序（反轉；一個固定 seed 的隨機順序）下推論，
   與原本的順序平均，取代原本的版本。同一頁的句子順序不變；只有一頁的題目沿用原本的機率。L 組（沒有存 adapter）、encoder、逐句的組不變。
3. 上傳規則（動態）：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。其他組合只列出來參考。

不訓練。第一部分（GPU）等 22d 完成後推論並存快取；第二部分（CPU）合併。
""")
md("## 第一部分：重新排序推論（GPU）\n\n`SUB22F_TEST=1` 是快速檢查：不等 22d（基礎＝22），只處理前 40 題，快取前綴不同。")
code(C_PARAM)
code(C_DATA)
code(HELPERS)
code(PERM_CELL)
md("## 第二部分：合併（CPU；與 submission 22d 相同的程式，換上頁面順序平均的組）")
code(D_PARAM)
code(D_DATA)
code(D_EVAL)
code(D_CSV)
md("""
# Report — Submission 22f

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22d 的組合，其中有存 adapter 的 LLM 成員改為三種證據頁面順序的平均（permutation self-consistency）。證據沿用 submission 20c。不另外訓練。

## References

- Tang et al., *Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in Large Language Models*, NAACL 2024。
- 其他各組的方法與文獻見 submission 22、22c、22d 的 notebook。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
