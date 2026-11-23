# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_retrain49n.ipynb: retrain 49's encoder group n (49's recipe: seed 2026, 1-epoch OCNLI warm-up
without neutral, then 2 CFEVER epochs) and this time save the weights (49's run kept only the probabilities).

Changes to the 49 notebook (all in the encoder cell; everything after that cell is dropped, so no submission file is written):
- assert that 49's cached probabilities exist under the same name, i.e. the training fingerprint (recipe + data) is identical;
- train anyway, save the weights to models/classifiers/cls_model_sub49n_<model>_<fingerprint>/;
- probabilities go to cls_probs_sub49n_*.retrain.pt, so the cached files used by 49 stay untouched.
Run from the project root:  python analysis/notebook_builders/build_retrain49n.py [--force]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path("NLP_HW3_NTHU_115065538_retrain49n.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb49.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb49.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "new_probs = {}" in "".join(c["source"]))
text = "".join(cells[i]["source"])


def swap(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)


swap('    if cache_path.exists():\n',
     '    assert SMOKE or cache_path.exists(), f"fingerprint differs from 49: {cache_path.name}"   # 重新訓練：設定與資料必須與 49 相同\n'
     '    model_dir = CLASSIFIER_DIR / f"cls_model_{NEW_PREFIX}_{short_name}_{train_fp}"   # 本次：存下權重\n'
     '    cache_path = cache_path.with_suffix(".retrain.pt")\n'
     '    if cache_path.exists() and (model_dir / "model.safetensors").exists():\n')
swap('    probs = {split: pair_logits(',
     '    member.save_pretrained(model_dir)\n'
     '    tok.save_pretrained(model_dir)\n'
     '    print("  已儲存分類器權重：", model_dir, flush=True)\n'
     '    probs = {split: pair_logits(')
cells[i]["source"] = text.splitlines(keepends=True)
notebook["cells"] = cells[:i + 1]
cells[0]["source"] = ["# 重新訓練 49 的 n 組四個 encoder（49 的設定，seed 2026，OCNLI warm-up），存下權重\n", "\n",
                      "49 的原始執行只存了機率；這次存權重。機率另存為 `.retrain.pt`，不覆蓋 49 用的快取。\n"]
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(notebook["cells"]))
