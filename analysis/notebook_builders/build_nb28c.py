# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28c.ipynb: 28b's gate and mix with a ZERO-SHOT, per-sentence NLI specialist.

28b's specialist is still trained on CFEVER data, whose synthetic NEI teaches "disagrees with the page -> NEI". Here the
specialist never sees CFEVER training data: IDEA-CCNL/Erlangshen-Roberta-330M-NLI (already fine-tuned for Chinese NLI;
labels 0 contradiction / 1 neutral / 2 entailment) reads (page title：evidence sentence, claim) for EACH of the 5 evidence
sentences separately, so a one-word contradiction is not diluted by the other sentences. REFUTES score = the highest
P(contradiction) over the 5 sentences. No training (inference only).
Gate and mix are 28b's, unchanged and predeclared (base = 24e; AUC on dev claims whose 24e top-2 are REFUTES/NEI and whose
gold label is REFUTES or NEI; if passed, that pair's REFUTES share = 0.5 x 24e + 0.5 x score; otherwise 28c = 24e).
Run from the project root:  python analysis/notebook_builders/build_nb28c.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28c.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb28b.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb28b.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]


def swap(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def code_with(marker):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and marker in "".join(c["source"])]
    assert len(hits) == 1, (marker, hits)
    return hits[0]


param = code_with('EXPERIMENT_TAG = "submission-28b"')
text = "".join(cells[param]["source"])
text = swap(text, 'EXPERIMENT_TAG = "submission-28b"', 'EXPERIMENT_TAG = "submission-28c"')
text = swap(text, 'SPEC_PREFIX = "sub28bS"            # refutes／NEI 專家（本次）\n'
                  'SPEC_MODELS = [("IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 2e-5), ("hfl/chinese-roberta-wwm-ext-large", 2e-5)]\n'
                  'SPEC_EPOCHS, SPEC_BATCH, SPEC_ACCUM, SPEC_MAX_LEN, SPEC_MIX = 2, 4, 4, 512, 0.5   # 事先固定\n',
            'SPEC_PREFIX = "sub28cZ"            # refutes／NEI 專家（本次）：零樣本、逐句的 NLI\n'
            'NLI_MODEL, NLI_CONTRADICTION = "IDEA-CCNL/Erlangshen-Roberta-330M-NLI", 0   # 標籤：0 矛盾／1 中立／2 蘊含\n'
            'SPEC_MAX_LEN, SPEC_MIX = 256, 0.5  # 事先固定\n')
text = swap(text, 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28C_SMOKE") == "1"')
text = swap(text, '240, "submission-28b-smoke", "sub28bsmokeN", "sub28bsmokeP", "sub28bsmokeW", "sub28bsmokeK", "sub28bsmokeX", "sub28bsmokeY")\n'
                  '    SPEC_PREFIX = "sub28bsmokeS"',
            '240, "submission-28c-smoke", "sub28csmokeN", "sub28csmokeP", "sub28csmokeW", "sub28csmokeK", "sub28csmokeX", "sub28csmokeY")\n'
            '    SPEC_PREFIX = "sub28csmokeZ"')
cells[param]["source"] = text.splitlines(keepends=True)

ZERO_SHOT_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# refutes／NEI 專家（零樣本、逐句）：已做過中文 NLI 微調的 Erlangshen-Roberta-330M-NLI，不用 CFEVER 訓練資料。
# 對 5 句證據逐句讀（頁面標題：句子, claim），取 5 句中最高的 P(矛盾) 作為 refutes 分數。結果依 fingerprint 存成快取。
from transformers import AutoModelForSequenceClassification
R_ID, N_ID = label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]
SPEC_SPLITS = {"dev": (list(dev_df["claim"]), dev_evidence_20c), "test": (list(test_df["claim"]), test_evidence_20c)}

def zero_shot_scores(claims, evidence_lists, tok, model):
    pairs, owner = [], []
    for i, (claim, evidence) in enumerate(zip(claims, evidence_lists)):
        for page, sid in [tuple(e) for e in evidence[:EVIDENCE_TOP_K]]:
            sentence = page_sentences.get(page, {}).get(sid)
            if sentence:
                pairs.append((base_title(page) + "：" + sentence, claim))
                owner.append(i)
    contra = torch.zeros(len(pairs))
    with torch.no_grad():
        for s in range(0, len(pairs), 64):
            batch = pairs[s:s + 64]
            enc = tok([a for a, _ in batch], [b for _, b in batch], truncation="only_first", max_length=SPEC_MAX_LEN,
                      padding=True, return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=USE_AMP):
                contra[s:s + len(batch)] = model(**enc).logits.float().softmax(-1)[:, NLI_CONTRADICTION].cpu()
    score = torch.zeros(len(claims))
    for k, i in enumerate(owner):
        score[i] = max(score[i], contra[k])
    return score

fp = fingerprint(SPEC_PREFIX, NLI_MODEL, NLI_CONTRADICTION, SPEC_MAX_LEN, EVIDENCE_TOP_K, SPEC_SPLITS["dev"], SPEC_SPLITS["test"])
path = PROBS_DIR / f"cls_probs_{SPEC_PREFIX}_{NLI_MODEL.split('/')[-1]}_{fp}.pt"
if path.exists():
    spec_r = torch.load(path, map_location="cpu", weights_only=True)
    print("讀取零樣本 NLI 的分數：", path.name)
else:
    started = time.time()
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device).eval()
    assert model.config.id2label[NLI_CONTRADICTION].upper().startswith("CONTRADICTION")
    spec_r = {split: zero_shot_scores(claims, evidence, tok, model) for split, (claims, evidence) in SPEC_SPLITS.items()}
    torch.save(spec_r, path)
    del model
    torch.cuda.empty_cache()
    print(f"零樣本 NLI：{(time.time() - started) / 60:.1f} 分鐘")
rn = (gold_ids == R_ID) | (gold_ids == N_ID)
for cut in (0.3, 0.5, 0.7):
    pred_r = spec_r["dev"][rn] > cut
    print(f"  dev refutes／NEI 題目：P(矛盾) > {cut} 判 refutes 的正確率 {(pred_r == (gold_ids[rn] == R_ID)).float().mean().item():.4f}")
'''
spec = code_with("refutes／NEI 專家：只回答")
cells[spec]["source"] = ZERO_SHOT_CELL.strip("\n").splitlines(keepends=True)

ev = code_with('PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
text = "".join(cells[ev]["source"])
text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', 'PRIMARY = f"submission 28c（本次，24e＋零樣本逐句 NLI 專家）"')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28c — 24e＋零樣本、逐句的 NLI 專家（與 28b 相同的 gate）

28b 的專家仍以 CFEVER 資料訓練，而其中的合成 NEI 會教模型「與頁面不一致 → NEI」。本次的專家**完全不看 CFEVER 訓練資料**：
已做過中文 NLI 微調的 `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`（標籤 0 矛盾／1 中立／2 蘊含）對 5 句證據**逐句**讀（頁面標題：句子, claim），
所以一個詞的矛盾不會被其他句子稀釋；refutes 分數＝5 句中最高的 P(矛盾)。不需要訓練。

**事先固定**：gate 與混合與 28b 相同（base＝24e；在 24e 前兩名為 refutes／NEI、標準答案為 refutes 或 NEI 的 dev 題目上比較 AUC；
通過才以 0.5 比例重新分配這兩類的機率，否則 28c＝24e）。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n只需要推論（約 15 分鐘）；其餘全部讀取快取。`SUB28C_SMOKE=1` 是快速測試。")
llm_md = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## 5."))
set_md(llm_md, "## 5. Mini LLM 分類器（全部讀取快取）與零樣本 NLI 專家")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28b", "# Report — Submission 28c", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合；另以已做過中文 NLI 微調的 Erlangshen-Roberta-330M-NLI 零樣本、逐句判斷 claim 與每一句證據是否矛盾，"
                       "在 24e 前兩名為 refutes／NEI 的題目上，以事先固定的 gate 與 0.5 比例重新分配這兩類的機率；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
