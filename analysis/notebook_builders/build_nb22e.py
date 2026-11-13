# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission22e.ipynb.

Submission 22e: per-sentence verification (22c's S method) with more adapters. Group T = the H adapters (21c) and the
P adapters (22) each judging every top-5 sentence of 20c's evidence alone; per claim normalise(max P(sup), max P(ref),
min P(NEI)); claims without evidence fall back to that adapter's full-context probabilities.
Predeclared rule (written before 22c reported):
  - Base = 22d's final (which the notebook reproduces from 22d's diagnostics).
  - T is added only if S was selected in 22d (i.e. 22 + S beat 22 in 22c). Otherwise 22e = 22d (nothing new to upload).
  - Upload rule: dynamic (current_best.json + 15).
Part 1 (GPU) computes T's per-sentence probabilities and caches them; it checks each reloaded adapter against its own
full-context cache first. Part 2 (CPU) waits for 22d and combines cached probabilities (22d's code with T added).
  python analysis/notebook_builders/build_nb22e.py [--force] [--out PATH] [--precompute]
--precompute builds only part 1 (to fill the caches while 22c is still running).
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PRECOMPUTE = "--precompute" in sys.argv
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission22e.ipynb")


def cells_of(builder):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "nb.ipynb"
        subprocess.run([sys.executable, f"analysis/notebook_builders/{builder}", "--force", "--out", str(path)], check=True,
                       stdout=subprocess.DEVNULL)
        return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


C_PARAM, C_DATA, _, _, _, _, C_LLM, _, C_S, _, _ = cells_of("build_nb22c.py")
D_PARAM, D_DATA, D_EVAL, D_CSV = cells_of("build_nb22d.py")

# ---- part 1: parameters, data, LLM helpers (no training loop), T inference ----
C_PARAM = swap(C_PARAM, 'EXPERIMENT_TAG = "submission-22c"', 'EXPERIMENT_TAG = "submission-22e"')
HELPERS = C_LLM[:C_LLM.index("gold_ids = torch.tensor(")]   # prompt、encode_prompts、collate、answer_logits、train_llm（不使用）、predict_llm

T_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# T 組：H 組（21c）與 P 組（22）的 LoRA adapter 逐句推論（與 22c 的 S 組相同的方法，不訓練）。
# 兩組都是可訓練分類層（H 方式）：先掛上 cls_head，再由 PeftModel 載入 adapter（含 cls_head 的權重）。
# 載入後先在整段證據的前 300 題 dev 上重新推論，與該 adapter 原本的機率快取比對（> 0.99 相同）。
def per_sentence_inputs(data, evidence_list):
    claims, contexts, owner = [], [], []
    for i, (claim, evidence) in enumerate(zip(data["claim"], evidence_list)):
        for e in evidence[:EVIDENCE_TOP_K]:
            claims.append(claim); contexts.append(build_context([e])); owner.append(i)
    return claims, contexts, owner

T_SOURCES = [("H", "sub21c"), ("P", "sub22")]
T_INPUTS = {"dev": per_sentence_inputs(dev_df, dev_evidence_20c), "test": per_sentence_inputs(test_df, test_evidence_20c)}
t_fp = fingerprint("per-sentence", "max-sup max-ref min-nei", {split: v[:2] for split, v in T_INPUTS.items()})
print("逐句推論的筆數：", {split: len(v[0]) for split, v in T_INPUTS.items()})
for group, prefix in T_SOURCES:
    for model_name, _ in LLM_MEMBERS:
        short_name = model_name.split("/")[-1]
        adapters = sorted(glob.glob(str(CLASSIFIER_DIR / f"{prefix}_{short_name}_lora_*")))
        assert len(adapters) == 1, adapters
        adapter_dir = Path(adapters[0])
        cache_path = PROBS_DIR / f"cls_probs_sub22eT{group}_{short_name}_{fingerprint(adapter_dir.name, t_fp)}.pt"
        if cache_path.exists():
            print("讀取 fingerprint 相同的逐句機率：", cache_path.name)
            continue
        started = time.time()
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
        model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False).to(device)   # 權重由 adapter 載入
        model = PeftModel.from_pretrained(model, adapter_dir)
        answer_ids = torch.tensor([tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"], device=device)
        full = glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_{short_name}_*.pt"))
        assert len(full) == 1, full
        check = predict_llm(model, tok, encode_prompts(tok, dev_df["claim"][:300], dev_contexts_20c[:300]), answer_ids)
        agree = (check.argmax(1) == torch.load(full[0], map_location="cpu", weights_only=True)["dev"][:300].argmax(1)).float().mean().item()
        print(f"{group} 組 {model_name}：重新載入的 adapter 與原本的快取相同 {agree:.4f}", flush=True)
        assert agree > 0.99, f"{group} 組 {model_name}：重新載入的 adapter 與快取只有 {agree:.4f} 相同"
        raw = {split: predict_llm(model, tok, encode_prompts(tok, claims, contexts), answer_ids)
               for split, (claims, contexts, _) in T_INPUTS.items()}
        temporary = cache_path.with_suffix(".tmp")
        torch.save(raw, temporary)
        os.replace(temporary, cache_path)
        print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
'''

# ---- part 2: 22d's combination code with T added ----
D_PARAM = swap(D_PARAM, 'EXPERIMENT_TAG = "submission-22d"', 'EXPERIMENT_TAG = "submission-22e"')
D_PARAM = swap(D_PARAM, 'NO_WAIT = os.environ.get("SUB22D_NO_WAIT") == "1"', 'NO_WAIT = os.environ.get("SUB22E_NO_WAIT") == "1"')
D_PARAM = swap(D_PARAM, 'for tag in ("22b", "22c"):', 'for tag in ("22b", "22c", "22d"):')
D_DATA += r'''

# T 組：H、P 組 adapter 的逐句機率，彙整方式與 S 組相同；沒有證據句的題目用該 adapter 整段證據的機率。
owners = {split: [i for i, ev in enumerate(evidence) for _ in ev[:EVIDENCE_TOP_K]]
          for split, evidence in (("dev", dev_evidence_20c), ("test", test_evidence_20c))}
group_probs["T"] = {}
for g in "HP":
    raw_t = load_group(f"sub22eT{g}", QWEN)
    assert raw_t is not None, f"找不到 T 組（{g}）的逐句機率：請先執行第一部分"
    for short in QWEN:
        assert all(len(raw_t[short][split]) == len(owners[split]) for split in owners), "逐句機率的筆數與 20c 證據不符"
        group_probs["T"][f"{g}:{short}"] = {split: aggregate(raw_t[short][split], owners[split], group_probs[g][short][split]) for split in owners}
print("T 組：已載入", list(group_probs["T"]))
'''
start, end = D_EVAL.index("# 2) 事先固定的選擇"), D_EVAL.index("final_dev = group_mean(FINAL")
D_EVAL = D_EVAL[:start] + r'''# 2) 事先固定的選擇：重現 22d 的最終組合；只有在 22d 選入 S 組（22＋S 在 22c 中高於 22）時才加入 T 組。
diag22d = read_diag("22d")
base_groups = diag22d["final_groups"]
assert strict(base_groups) == diag22d["final"]["strict_hits"], "無法重現 submission 22d 的結果"
selected = "T" if "S" in diag22d["selected"] else ""
FINAL = base_groups + selected
print(f"22d 的最終組合 {base_groups}（{diag22d['final']['strict_hits']}）；22d {'選入' if selected else '未選入'} S 組 → 最終組合：{FINAL}")
metrics = {"sub22_strict": sub22_strict, "sub22d_final": base_groups, "selected": selected, "final_groups": FINAL, "reference_subsets": {}}
for groups in dict.fromkeys([BASE, base_groups, base_groups + "T", BASE + "T", BASE + "S", BASE + "ST", "T", "S", "M"]):
    metrics["reference_subsets"][groups] = value = strict(groups)
    print(f"  參考 {groups:10s} strict {value}")

''' + D_EVAL[end:]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 22e — 逐句驗證用更多的 adapter（T 組）

22c 的 S 組只用 M 組的 adapter 逐句推論。本次讓 H 組（21c）與 P 組（22）的 adapter 也逐句推論，彙整方式相同
（每題 max P(supports)、max P(refutes)、min P(NEI)，重新正規化），成為 T 組。不訓練。

**事先固定的規則**（在 22c 回報之前寫下）：

1. 先重現 submission 22d 的最終組合與分數。
2. 只有在 22d 選入 S 組（即 22c 中「22＋S」高於 22）時才加入 T 組；否則 22e 與 22d 相同，沒有新的東西可上傳。
3. 上傳規則（動態）：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。其他組合只列出來參考。

第一部分（GPU）計算 T 組的逐句機率並存成快取；第二部分（CPU）等 22d 完成後合併。
""")
md("## 第一部分：T 組逐句推論（GPU）")
code(C_PARAM)
code(C_DATA)
code(HELPERS)
code(T_CELL)
if not PRECOMPUTE:
    md("## 第二部分：合併（CPU；與 submission 22d 相同的程式，加上 T 組）\n\n`SUB22E_NO_WAIT=1` 是測試用：不等待 22b／22c／22d。")
    code(D_PARAM)
    code(D_DATA)
    code(D_EVAL)
    code(D_CSV)
md("""
# Report — Submission 22e

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：submission 22d 的組合；若 22c 的逐句驗證（S 組）有幫助，另外加入 H、P 組 adapter 的逐句驗證（T 組）。證據沿用 submission 20c。不另外訓練。

## References

- Liu et al., *Fine-grained Fact Verification with Kernel Graph Attention Network*, ACL 2020；Subramanian & Lee, *Hierarchical Evidence Set Modeling for Automated Fact Extraction and Verification*, EMNLP 2020。
- 其他各組的方法與文獻見 submission 22、22b、22c、22d 的 notebook。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
