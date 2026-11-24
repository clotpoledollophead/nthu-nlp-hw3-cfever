# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build the Kaggle notebooks: a final submission (24e by default; --base 29e for the second pick, 37e for the self-training
variant of 29e, 41c for 29e + the conservative rule step, 49 for 29e with group a's encoders warmed up on OCNLI, 28o for the earlier second pick) as a notebook that runs on Kaggle (24e -> NLP_HW3_NTHU_115065538_kaggle_24e.ipynb, and so on).

It is the submission notebook with:
  - a setup cell first: on Kaggle it finds the competition files and the saved-results dataset under /kaggle/input,
    links the competition files into /kaggle/working, copies the saved results there (the notebook writes outputs),
    and, if OpenCC is not installed, provides it from the pre-converted OCNLI sentences in the dataset;
  - a last cell that copies the result to /kaggle/working/submission.csv;
  - the public leaderboard score filled into the report.
29e also uses OpenCC t2s (詞林 lookup): without OpenCC it reads the pre-converted words in data/opencc_t2s.json.
Off Kaggle (no /kaggle/input) the setup cell does nothing, so the notebook also runs locally like 24e.
KAGGLE_INPUT_DIR / KAGGLE_WORKING_DIR override the two folders (used for the local Kaggle-layout test).
Run from the project root:  python analysis/notebook_builders/build_nb_kaggle.py [--base 24e|29e|37e|41c|49|28o] [--force] [--out PATH]
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "24e"
PUBLIC = {"24e": "0.90200", "28o": "0.90100", "29e": "0.90100", "37e": "0.90100", "41c": "0.90100", "49": "0.90100"}
assert BASE in PUBLIC
DEFAULT_OUT = f"NLP_HW3_NTHU_115065538_kaggle_{BASE}.ipynb"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path(DEFAULT_OUT)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / f"nb{BASE}.ipynb"
    subprocess.run([sys.executable, f"analysis/notebook_builders/build_nb{BASE}.py", "--force", "--out", str(path)], check=True,
                   stdout=subprocess.DEVNULL)
    notebook = json.loads(path.read_text(encoding="utf-8"))

SETUP_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# Kaggle 設定：在 /kaggle/input 找到競賽資料與「已存結果」dataset，在 /kaggle/working 建立工作資料夾。
# 不在 Kaggle 上時（沒有 /kaggle/input）這一格什麼都不做。
import os
import shutil
import sys
from pathlib import Path

KAGGLE_INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
KAGGLE_WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
ON_KAGGLE = KAGGLE_INPUT.exists()
if ON_KAGGLE:
    def find_one(name):
        hits = sorted(Path(root) / name for root, _, files in os.walk(KAGGLE_INPUT, followlinks=True) if name in files)
        assert len(hits) == 1, f"/kaggle/input 中應該剛好有一個 {name}：{hits}"
        return hits[0]
    KAGGLE_WORKING.mkdir(parents=True, exist_ok=True)
    os.chdir(KAGGLE_WORKING)
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "wiki_pages.jsonl", "sample_submission.csv"):
        if not Path(name).exists():
            os.symlink(find_one(name), name)
    if not Path("bert_student_output").exists():
        saved = find_one("current_best.json").parent   # 已存結果 dataset 中的 bert_student_output/
        shutil.copytree(saved, "bert_student_output", copy_function=lambda s, d: os.symlink(os.path.abspath(s), d) if os.path.getsize(s) >= 50 * 2**20 else shutil.copy2(s, d))   # 大檔（模型權重）用 symlink，不佔 /kaggle/working 的空間
        print("已複製已存結果：", saved, "→", KAGGLE_WORKING / "bert_student_output")
    try:
        if os.environ.get("FORCE_OPENCC_SHIM") == "1":
            raise ImportError
        import opencc  # noqa: F401
    except ImportError:
        # 沒有 OpenCC（且不需要網路）：用 dataset 中預先轉好的 OCNLI 繁體句子。
        Path("opencc_shim").mkdir(exist_ok=True)
        Path("opencc_shim/opencc.py").write_text(
            "import json\n"
            "_MAP = json.load(open('bert_student_output/data/ocnli_s2t.json', encoding='utf-8'))\n"
            "try:\n"
            "    _T2S = json.load(open('bert_student_output/data/opencc_t2s.json', encoding='utf-8'))\n"
            "except FileNotFoundError:\n"
            "    _T2S = {}\n"
            "class OpenCC:\n"
            "    def __init__(self, config):\n"
            "        self.config = config\n"
            "    def convert(self, text):\n"
            "        if self.config.startswith('s2t') and text in _MAP:\n"
            "            return _MAP[text]\n"
            "        if self.config.startswith('t2s') and text in _T2S:\n"
            "            return _T2S[text]\n"
            "        raise KeyError(f'OpenCC 未安裝，且沒有預先轉換的句子（{self.config}）：{text[:30]}')\n", encoding="utf-8")
        sys.path.insert(0, str(Path("opencc_shim").resolve()))
        sys.modules.pop("opencc", None)
        print("OpenCC 未安裝：改用 dataset 中預先轉換的句子")
    print("工作資料夾：", Path.cwd())
'''

FINAL_CELL = r'''
# Written with help from Claude (Anthropic), a generative AI assistant.
# Kaggle：把結果複製成 /kaggle/working/submission.csv。
if ON_KAGGLE:
    shutil.copy2(OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv", "submission.csv")
    print("已寫出", Path("submission.csv").resolve(), "；", len(pd.read_csv("submission.csv")), "筆")
'''


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


sys.path.insert(0, str(Path(__file__).parent))
import kaggle_first_reader  # noqa: E402

cells = notebook["cells"]
cells.insert(1, cell("markdown", """
## 0. Kaggle 設定

在 Kaggle 上執行時，請加入兩個 Input：(1) 競賽資料（`train.jsonl`、`dev.jsonl`、`test.jsonl`、`wiki_pages.jsonl`、`sample_submission.csv`）；
(2) 已存結果的 dataset（內含 `bert_student_output/`：各模型的預測機率、re-ranker 分數、證據清單、OCNLI）。
這一格把它們放到 `/kaggle/working`；之後的程式格會偵測到預測機率的快取並直接讀取，不需要 GPU 重新訓練。
最後一格把結果寫成 `/kaggle/working/submission.csv`。
"""))
cells.insert(2, cell("code", SETUP_CELL))
report = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
cells.insert(report, cell("code", FINAL_CELL))
report += 1
text = "".join(cells[report]["source"])
REPORT_FILE = Path(f"analysis/kaggle/report_{BASE}.md")   # full homework report, if written
if REPORT_FILE.exists():
    text = REPORT_FILE.read_text(encoding="utf-8").strip("\n")
cells[report]["source"] = text.replace("Your public leaderboard score: **待填**", f"Your public leaderboard score: **{PUBLIC[BASE]}**", 1).splitlines(keepends=True)
assert PUBLIC[BASE] in "".join(cells[report]["source"])
# 寫給第一次讀的人：markdown、註解與訊息不提其他次的實驗（程式邏輯不變）。
cells[:], leftover, _ = kaggle_first_reader.clean(cells, BASE, cell)
for i, line in leftover:
    print(f"  still mentions another run (cell {i}): {line[:150]}")
# 41c／49：去掉最終執行用不到的實驗機制（smoke、GPU 排程、上傳門檻、關閉的選項），長的程式格分段並加上小標題。
import kaggle_polish  # noqa: E402
cells[:] = kaggle_polish.polish(cells, BASE, cell)
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
