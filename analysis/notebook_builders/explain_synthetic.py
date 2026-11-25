# Written with help from Claude (Anthropic), a generative AI assistant.
"""Explain how the synthetic refutes / NEI training examples are built (both final reports, Q3; in place; after explain_models.py).
Wording follows the training-data code (build_training / add_partial_nei in the notebooks). No LLM-generated data is involved.
Usage: nlp-hw3/bin/python analysis/notebook_builders/explain_synthetic.py"""
import json
from pathlib import Path

OLD = ("- 合成 refutes：改數字、反義詞替換、「是→不是」。\n- 合成 NEI：\n  - 拿掉全部標準證據，只留下 re-ranker 找到的其他句子。\n"
       "  - 跨頁 supports claim 拿掉一頁的證據。\n- 各類別大致平衡，約 33K 筆。")
NEW = """- **為什麼要合成資料**：train 中 supports 最多，refutes 與 NEI 較少。合成的例子補足這兩類，讓三類大致平衡（約 33K 筆）。全部用固定規則產生，沒有使用任何生成式模型。
- **合成 refutes**：從 supports claim 出發，依序嘗試三種改法，每個 claim 最多產生一筆，證據維持原本的標準證據：
  - **改數字**：claim 中的年份加減 1–30 年，其他數字增減 20–60%（例如「1997年開始興建」→「2011年開始興建」）；
  - **反義詞替換**：用 34 組反義詞互換（增加↔減少、最早↔最晚、東部↔西部……）；
  - **加上否定**：把「是」改成「不是」。
- **合成 NEI**：讓模型看到「證據與 claim 同一個主題、卻少了關鍵句」的情況，這正是真實 NEI 題目的樣子：
  - **拿掉全部標準證據**：從一題 supports／refutes claim 的候選句中刪掉所有標準證據句，用 re-ranker 排名最高的其餘句子補滿 5 句，標成 NEI。
    示意：若 claim「某漫畫家身高170公分以上」的標準證據是該人物頁面的「身高173公分。」，拿掉這句後剩下的是同一頁的其他句子（出身地、作品等），無法判斷身高，所以標成 NEI。
  - **部分證據**（只用在 LLM 的 H、P、W、X、Y 組）：標準證據跨兩個以上頁面的 supports claim，隨機拿掉其中一個頁面的證據句、保留其他頁面的，再用其他頁面的非標準證據補滿 5 句，標成 NEI（約 1,500 筆）。
    這教模型：只找到一半的證據時不能判 supports。若拿掉後仍剩下一組完整的標準證據，就不產生這一筆。
  - X、Y 兩組的訓練資料去掉「由 refutes claim 產生的合成 NEI」：refutes claim 拿掉證據後與真實的 NEI 太像，會讓模型把 refutes 判成 NEI。"""

for tag in ("66-49", "66-41c"):
    p = Path(f"NLP_HW3_NTHU_115065538_kaggle_{tag}.ipynb"); nb = json.loads(p.read_text(encoding="utf-8"))
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("# Report"))
    t = "".join(nb["cells"][i]["source"])
    assert t.count(OLD) == 1, tag
    nb["cells"][i]["source"] = t.replace(OLD, NEW).splitlines(keepends=True); p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("explained synthetic data in", p)
