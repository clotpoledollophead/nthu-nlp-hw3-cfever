# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission28l.ipynb: mix test of every cached REFUTES-vs-NEI specialist with 24e (CPU only).

28b-28k required a specialist to beat 24e ALONE (AUC). A weaker specialist can still help if its errors differ. Predeclared:
  for each specialist with a cache (28b, 28c, 28d, 28e, 28h, 28i, 28j, 28k), combined REFUTES share =
  0.7 x 24e's P(R)/(P(R)+P(N)) + 0.3 x specialist score; dev AUC on 28b's hard claims. The specialist with the highest combined
  AUC is used if that AUC > 24e's; then on claims whose 24e top-2 are REFUTES/NEI, that pair's mass is re-split by the combined
  share. Otherwise 28l = 24e. Picking the best of up to 8 on dev is a selection step: expect some optimism in its dev score.
Run from the project root (after 28h-28k):  python analysis/notebook_builders/build_nb28l.py [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission28l.ipynb")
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
text = swap(text, 'EXPERIMENT_TAG = "submission-28b"', 'EXPERIMENT_TAG = "submission-28l"')
text = swap(text, 'SMOKE = os.environ.get("SUB28B_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB28L_SMOKE") == "1"')
text = swap(text, '"submission-28b-smoke"', '"submission-28l-smoke"')
text += ('\nSPEC_CACHES = {"28b": "sub28bS", "28c": "sub28cZ", "28d": "sub28dT", "28e": "sub28eZ",\n'
         '               "28h": "sub28hS", "28i": "sub28iS", "28j": "sub28jS", "28k": "sub28kS", "28m": "sub28mS"}   # 各專家的機率快取\n'
         'SPEC_WEIGHT = 0.3   # 事先固定：合併的 refutes 比例＝0.7×24e＋0.3×專家\n')
cells[param]["source"] = text.splitlines(keepends=True)

LOAD_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# 讀取所有 refutes／NEI 專家的快取（不訓練）。同一個專家有兩個模型時取平均。
R_ID, N_ID = label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]
spec_all = {}
for name, prefix in SPEC_CACHES.items():
    files = sorted(PROBS_DIR.glob(f"cls_probs_{prefix}_*.pt"))
    if not files:
        print(f"  {name}：沒有快取，略過")
        continue
    loaded = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    spec_all[name] = {split: torch.stack([x[split].float() for x in loaded]).mean(0) for split in ("dev", "test")}
    print(f"  {name}：{', '.join(f.name for f in files)}")
'''
spec = code_with("refutes／NEI 專家：只回答")
cells[spec]["source"] = LOAD_CELL.strip("\n").splitlines(keepends=True)

ev = code_with('PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"')
text = "".join(cells[ev]["source"])
start = text.index('base_dev = _plain_group_mean(BASE_24E, "dev")')
end = text.index("hits = {}\n")
text = text[:start] + r'''base_dev = _plain_group_mean(BASE_24E, "dev")
hard = _rn_pair(base_dev) & ((gold_ids == R_ID) | (gold_ids == N_ID))
ens_share = base_dev[:, R_ID] / (base_dev[:, R_ID] + base_dev[:, N_ID])
gate = {"hard_claims": int(hard.sum()), "ensemble_auc": _auc(ens_share[hard], gold_ids[hard] == R_ID), "alone": {}, "combined": {}}
for name, s in spec_all.items():
    gate["alone"][name] = _auc(s["dev"][hard], gold_ids[hard] == R_ID)
    gate["combined"][name] = _auc(((1 - SPEC_WEIGHT) * ens_share + SPEC_WEIGHT * s["dev"])[hard], gold_ids[hard] == R_ID)
    print(f"  {name}：單獨 AUC {gate['alone'][name]:.4f}，與 24e 合併 AUC {gate['combined'][name]:.4f}")
gate["best"] = max(gate["combined"], key=gate["combined"].get)
gate["passed"] = bool(gate["combined"][gate["best"]] > gate["ensemble_auc"])
metrics["specialist_gate"] = gate
spec_r = spec_all[gate["best"]]
print(f"24e AUC {gate['ensemble_auc']:.4f}；最佳合併 {gate['best']} {gate['combined'][gate['best']]:.4f} →",
      "通過" if gate["passed"] else "未通過（28l＝24e）")

def group_mean(groups, split):
    if groups != "MIX":
        return _plain_group_mean(groups, split)
    p = _plain_group_mean(BASE_24E, split).clone()
    if not gate["passed"]:
        return p
    rn = _rn_pair(p)
    mass = p[:, R_ID] + p[:, N_ID]
    share = (1 - SPEC_WEIGHT) * p[:, R_ID] / mass + SPEC_WEIGHT * spec_r[split]
    p[rn, R_ID], p[rn, N_ID] = (mass * share)[rn], (mass * (1 - share))[rn]
    return p

''' + text[end:]
text = swap(text, 'PRIMARY = f"submission 28b（本次，24e＋refutes／NEI 專家）"', 'PRIMARY = f"submission 28l（本次，24e×0.7＋最佳專家×0.3）"')
cells[ev]["source"] = text.splitlines(keepends=True)


def set_md(index, text):
    cells[index]["source"] = text.strip("\n").splitlines(keepends=True)


set_md(0, """
# CFEVER：Submission 28l — 所有 refutes／NEI 專家與 24e 的合併測試

28b–28k 要求專家**單獨**的 AUC 高於 24e。但較弱的專家只要錯的地方不同，合併後仍可能有幫助。不需要訓練：讀取所有專家的快取（CPU）。

**事先固定**：每個專家的合併 refutes 比例＝0.7×24e 的 P(R)／(P(R)＋P(N))＋0.3×專家分數；在 28b 的困難 dev 題目上算 AUC。
合併 AUC 最高的專家若高於 24e，就在 24e 前兩名為 refutes／NEI 的題目上以合併比例重新分配這兩類的機率；否則 28l＝24e。
在 dev 上從最多 8 個專家中挑最好的，是一個挑選步驟：dev 分數會略為樂觀。

**事先固定的規則（動態）**：strict dev ≥ 目前最佳提交的 dev strict＋15（`bert_student_output/current_best.json`）。
""")
set_md(1, "## 1. 套件與參數\n\n不需要 GPU：所有模型與專家的機率都讀取快取。")
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
text = "".join(cells[report]["source"]).replace("# Report — Submission 28b", "# Report — Submission 28l", 1)
start = text.index("**方法**")
end = text.index("\n", start)
text = text[:start] + ("**方法**：submission 24e 的組合；在 24e 前兩名為 refutes／NEI 的題目上，以 0.7×24e＋0.3×refutes／NEI 專家（在 dev 上合併 AUC 最高者）"
                       "重新分配這兩類的機率（事先固定的 gate）；證據沿用 submission 20c。") + text[end:]
cells[report]["source"] = text.splitlines(keepends=True)

if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
