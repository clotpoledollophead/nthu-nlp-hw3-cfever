# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_retrain20fA.ipynb: retrain group a's four encoders (20f's recipe, seed 2026) to restore
their saved weights (cls_model_sub20fA_*/model.safetensors, deleted by mistake on 2026-11-22).

Changes to the 20f notebook (all in the encoder cell; everything after that cell is dropped, so no submission file is written):
- train even when the cached probabilities exist, and never load weights from model_dir (only config.json / tokenizer remain);
- assert that model_dir already exists, i.e. the training fingerprint (recipe + data) is identical to the original run;
- probabilities go to cls_probs_..._*.retrain.pt, so the cached files used by 29e / 41c / 49 stay untouched.
Run from the project root:  python analysis/notebook_builders/build_retrain20fA.py [--force]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path("NLP_HW3_NTHU_115065538_retrain20fA.ipynb")
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "nb20f.ipynb"
    subprocess.run([sys.executable, "analysis/notebook_builders/build_nb20f.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))
cells = notebook["cells"]
i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and "enc_probs = {}" in "".join(c["source"]))
text = "".join(cells[i]["source"])


def swap(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)


swap('cache_path = PROBS_DIR / f"cls_probs_{ENCODER_PREFIX}{group}_{short_name}_{fingerprint(train_fp, inference_fingerprint_20c)}.pt"',
     'cache_path = PROBS_DIR / f"cls_probs_{ENCODER_PREFIX}{group}_{short_name}_{fingerprint(train_fp, inference_fingerprint_20c)}.retrain.pt"\n'
     '        assert SMOKE or model_dir.exists(), f"fingerprint differs from the original run: {model_dir.name}"   # 重新訓練：設定與資料必須與原本相同')
swap('if (model_dir / "config.json").exists():', 'if (model_dir / "model.safetensors").exists():')
cells[i]["source"] = text.splitlines(keepends=True)
notebook["cells"] = cells[:i + 1]
cells[0]["source"] = ["# 重新訓練 a 組的四個 encoder（20f 的設定，seed 2026），存回權重\n", "\n",
                      "權重於 2026-11-22 被誤刪；只有訓練與存檔，機率另存為 `.retrain.pt`，不覆蓋 29e／41c／49 用的快取。\n"]
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(notebook["cells"]))
