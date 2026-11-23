# Written with help from Claude (Anthropic), a generative AI assistant.
"""Tidy the final Kaggle notebooks (41c, 49) after kaggle_first_reader: used by build_nb_kaggle.py.

What changes (the Kaggle-layout test must still reproduce each CSV byte for byte):
  - experiment machinery the final run never uses is removed: the smoke-test switches (SMOKE, TRAIN_LIMIT), GPU scheduling
    (CUDA_VISIBLE_DEVICES default, waiting for another GPU's caches), the dynamic upload threshold (current_best.json),
    and for 49 the switched-off options of the encoder cell (CMNLI, no-warm-up control, SWA, FGM);
  - long cells are split at natural boundaries and every code cell gets a short heading that says what it does.
Every edit must match exactly once (otherwise the build stops), so a change in the source notebooks cannot slip through.
"""
import re

ATTRIBUTION = "# Written with help from Claude (Anthropic), a generative AI assistant.\n"


def sub(text, old, new, regex=False, count=1):
    """Replace old with new; old must occur exactly `count` times."""
    found = len(re.findall(old, text, flags=re.M)) if regex else text.count(old)
    assert found == count, f"expected {count} match(es), found {found}: {old[:80]!r}"
    return re.sub(old, new, text, flags=re.M) if regex else text.replace(old, new)


def dedent_if(text, header):
    """Turn a top-level `if <cond>:` block into plain top-level code (the condition is always true in the final run)."""
    pattern = rf"^{re.escape(header)}\n((?:    .*\n|\n)+?)(?=^\S|\Z)"
    found = re.findall(pattern, text, flags=re.M)
    assert found, header
    return re.sub(pattern, lambda m: re.sub(r"^    ", "", m.group(1), flags=re.M), text, flags=re.M)


def drop_if(text, header, count=None):
    """Remove a top-level `if <cond>:` block whose condition is always false in the final run."""
    pattern = rf"^{re.escape(header)}.*\n(?:    .*\n)+"
    found = len(re.findall(pattern, text, flags=re.M))
    assert found and (count is None or found == count), (header, found)
    return re.sub(pattern, "", text, flags=re.M)


# ---- edits shared by both notebooks (parameter cell and the smoke / scheduling / upload machinery) ----
def common(text):
    if 'os.environ.setdefault("CUDA_VISIBLE_DEVICES"' in text:
        text = sub(text, 'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # 預設用第一張 GPU；排程會依空出來的 GPU 設定\n', "")
        text = sub(text, "UPLOAD_MARGIN = 15          # 事先固定：strict dev ≥ 目前最佳提交（current_best.json）＋15 才上傳（動態門檻）\n", "")
        text = sub(text, "TRAIN_LIMIT = None\n", "")
        text = sub(text, r'^SMOKE = os\.environ\.get\("SUB\w+_SMOKE"\) == "1"\nif SMOKE:\n(?:    .*\n)+', "", regex=True)
        text = sub(text, ', "| smoke：", SMOKE)', ")")
        text = sub(text, 'CURRENT_BEST = OUTPUT_DIR / "current_best.json"   # 目前最佳提交與其 dev strict（動態上傳門檻）\n', "")
    if re.search(r"^if TRAIN_LIMIT:", text, flags=re.M):
        text = drop_if(text, "if TRAIN_LIMIT:")
    return text


def polish_49(text):
    # ---- LLM cell: always read the caches; no scheduling hook ----
    if "LLM_RUNS = [" in text:
        text = sub(text, 'if not SMOKE:   # R、H 組（讀取快取）；smoke 時資料是抽樣的，快取對不上，所以不載入\n'
                         '    LLM_RUNS += [(g, g, prefix, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)\n'
                         '                 for g, prefix in (("R", "sub21b"), ("H", "sub21c")) if g in variant_strict]\n',
                   'LLM_RUNS += [(g, g, prefix, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)   # R、H 組（讀取快取）\n'
                   '             for g, prefix in (("R", "sub21b"), ("H", "sub21c")) if g in variant_strict]\n')
        text = sub(text, '        if os.environ.get("SUB27B_WAIT_FOR") == run_group:   # 這一組由另一張 GPU 訓練：等它的快取\n'
                         '            while not cache_path.exists():\n                time.sleep(60)\n            time.sleep(30)\n', "")
        text = sub(text, '            assert SMOKE, f"{run_group} 組 {model_name} 沒有機率快取：請先訓練並存下 N、R、H、P 組的機率"\n', "")
        text = sub(text, "   # 本次\n", "   # X、Y 組（讀取快取）\n", count=2)
    # ---- encoder cell (group n): only what the final run uses ----
    if "def train_pair_model" in text:
        text = sub(text, r"^SWA_ON = .*\n^SWA_EVERY = .*\n^FGM_EPS = .*\n", "", regex=True)
        text = sub(text, "NEW_WARM = True   # False＝不 warm-up（對照組）\n", "")
        text = sub(text, r"^CMNLI_MAX = .*\n^CMNLI_URL = .*\n", "", regex=True)
        text = sub(text, ", ckpt_dir, swa=False, fgm_eps=0.0):", ", ckpt_dir):")
        text = sub(text, r"中斷後接續。\n    swa：[^\n]*\n    fgm_eps > 0：[^\n]*\"\"\"", '中斷後接續。"""', regex=True)
        text = sub(text, r"^    swa_sum, swa_n = None, 0\n    emb = .*\n    def swa_snapshot\(\):\n(?:        .*\n)+", "", regex=True)
        text = sub(text, r"^        swa_sum, swa_n = state\.get\(\"swa_sum\"\).*\n        if swa_sum is not None:\n            swa_sum = .*\n", "", regex=True)
        text = sub(text, ',\n                    "swa_sum": swa_sum, "swa_n": swa_n}, temporary)', "}, temporary)")
        text = sub(text, r"^            if fgm_eps > 0 and emb\.grad is not None:\n(?:                .*\n)+", "", regex=True)
        text = sub(text, r"^            if swa and epoch == epochs - 1 and step % SWA_EVERY .*\n                swa_snapshot\(\)\n", "", regex=True)
        text = sub(text, r"^        if swa and epoch == epochs - 1:\n            swa_snapshot\(\)\n", "", regex=True)
        text = sub(text, r"^    if swa and swa_n:\n(?:        .*\n)+", "", regex=True)
        text = drop_if(text, "if CMNLI_MAX:", count=1)
        text = sub(text, r',\n\s*\*\(\("CMNLI", CMNLI_URL, CMNLI_MAX\) if CMNLI_MAX else \(\)\)', "", regex=True)
        text = sub(text, r',\n\s*\*\(\("SWA", SWA_EVERY\) if SWA_ON else \(\)\), \*\(\("FGM", FGM_EPS\) if FGM_EPS else \(\)\)', "", regex=True)
        text = sub(text, '*(("OCNLI entailment/contradiction warm-up", NEW_WARM_EPOCHS, fingerprint(nli_warm)) if NEW_WARM else ("no warm-up",))',
                   '"OCNLI entailment/contradiction warm-up", NEW_WARM_EPOCHS, fingerprint(nli_warm)')
        text = sub(text, "    if NEW_WARM and not (ckpt_dir", "    if not (ckpt_dir")
        text = sub(text, ", ckpt_dir, swa=SWA_ON, fgm_eps=FGM_EPS)", ", ckpt_dir)")
    # ---- combination cell: no smoke fallbacks, no upload threshold ----
    if 'V = CHOSEN if CHOSEN in group_probs else "N"' in text:
        text = sub(text, 'V = CHOSEN if CHOSEN in group_probs else "N"   # smoke 時不載入 R、H 組，彙整改用 N', "V = CHOSEN")
        text = sub(text, r"^# 上傳門檻（動態，事先固定）.*\n(?:.*\n)*?    print\(\"本次成為新的目前最佳，已更新\", CURRENT_BEST\.name\)\n", "", regex=True)
    while re.search(r"^if not SMOKE:\n", text, flags=re.M):
        text = dedent_if(text, "if not SMOKE:")
    return text


def polish_41c(text):
    if 'FOLD_PREFIX = "sub39vsmokeF" if SMOKE else "sub39F"' in text:
        text = sub(text, "# 39：交叉擬合與驗證器的設定", "# 交叉擬合與驗證器的設定")
        text = sub(text, 'FOLD_PREFIX = "sub39vsmokeF" if SMOKE else "sub39F"', 'FOLD_PREFIX = "sub39F"')
        text = sub(text, 'VAL_PREFIX = "sub39vsmokeV" if SMOKE else "sub39V"', 'VAL_PREFIX = "sub39V"')
        text = sub(text, 'ENC_VAL_PREFIX = "sub41csmoke" if SMOKE else "sub40"   # 完整執行時讀取驗證器的快取', 'ENC_VAL_PREFIX = "sub40"   # 驗證器的機率快取')
    if "def fold_files():" in text:
        text = sub(text, "# 讀取 4 份的 out-of-fold 預測（4 份可以在另一張 GPU 上訓練：完整執行時等待全部完成）。", "# 讀取 4 份的 out-of-fold 預測。")
        text = sub(text, "if not SMOKE:\n    while not all(fold_files().values()):\n        time.sleep(120)\n    time.sleep(30)\n", "")
    if "    if SMOKE:\n        cand = cand[:32]\n" in text:
        text = sub(text, "    if SMOKE:\n        cand = cand[:32]\n", "")
    if 'RULE_TAG = "smoke" if SMOKE else "41c"' in text:
        text = sub(text, 'RULE_TAG = "smoke" if SMOKE else "41c"', 'RULE_TAG = "41c"')
    if 'best = json.loads((OUTPUT_DIR / "current_best.json")' in text:
        text = sub(text, r'^best = json\.loads\(\(OUTPUT_DIR / "current_best\.json"\).*\n(?:.*\n){3}print\(f"目前最佳：.*\n\n', "", regex=True)
        text = sub(text, 'diag["upload"] = upload\n', "")
    return text


# ---- headings: (base, first line of the code that starts the new cell, heading markdown) ----
# A marker in the middle of a cell splits the cell there; a marker at the top of a cell only adds the heading.
SECTIONS = {
    "49": [
        ("partial_state = {", "### N 組的訓練資料：加入「部分證據 → NEI」\n\n跨頁面證據的 supports claim 移除一個頁面的證據、保留其餘，標成 NEI。"),
        ("# OCNLI（Hu et al., 2020）", "### OCNLI（warm-up 用）\n\n只保留 entailment／contradiction，轉成繁體。"),
        ("# X、Y 組的訓練資料", "### X、Y 組的訓練資料\n\n去掉由 refutes claim 產生的合成 NEI。"),
        ('PROMPT_PREFIX = "<|im_start|>user', "### Prompt、訓練與推論函式\n\n證據與敘述放進對話模板，以 A／B／C 三個答案位置的分數分類；LoRA 訓練。"),
        ("gold_ids = torch.tensor(", "### 各組 LLM 的機率\n\n每組兩個 mini LLM（Qwen3.5-0.8B、Qwen3-0.6B）；有快取時直接讀取。"),
        ("# M 組：先前存下的兩個 LoRA adapter", "### M 組：載入已存的 LoRA adapter 推論"),
        ("# U、Z 組：在證據前加上「差異」提示", "### 差異提示（CKIP 斷詞與詞性）\n\n找出 claim 與證據之間同類實詞的替換，供替換偵測使用。"),
        ("# n 組：a 組的四個 encoder", "### n 組 encoder：模型與訓練函式\n\n4 個 encoder，先在 OCNLI 上 warm-up 1 epoch，再訓練 CFEVER。"),
        ("enc_claims, enc_contexts, enc_targets = cls_claims", "### n 組 encoder 的機率\n\n有快取時直接讀取；沒有時訓練（需要 GPU）。"),
        ("def load_probs(path):", "### 載入各組機率、評分函式"),
        ("SUB22 = f\"組合", "### 各組合的定義"),
        ("# 事先固定：組合甲判 NEI", "### 甲乙合併\n\n組合甲判 NEI、組合乙判 supports 或 refutes 的題目，改用組合乙。"),
        ("# 事先固定：合併後判 NEI 的題目", "### 替換偵測：條件與輔助函式\n\nclaim 與證據只差一組同類實詞的替換時，把 NEI 改判為 refutes。"),
        ("# 同義改寫過濾。", "### 同義改寫過濾（同義詞詞林）\n\n替換的兩個詞是同義詞、數字相同或別名時，不改判。"),
        ("paraphrase_blocked = collections.Counter()", "### 套用替換偵測"),
        ("hits = {}", "### 評估各組合並得到最終預測"),
        ('sample_submission = pd.read_csv("sample_submission.csv")', None),
        ("ref29e = pd.read_csv(", "### 與 a 組版本（甲乙合併＋替換偵測）的比較"),
        ("# Kaggle：把結果複製成", "### 寫出 /kaggle/working/submission.csv"),
    ],
    "41c": [
        ("partial_state = {", "### N 組的訓練資料：加入「部分證據 → NEI」"),
        ("# 讀取 4 份的 out-of-fold 預測。", "### out-of-fold 預測與前兩名候選"),
        ("# Kaggle：把結果複製成", "### 寫出 /kaggle/working/submission.csv"),
    ],
}


def polish(cells, base, cell):
    """Return the tidied cell list for base 41c or 49 (other bases pass through unchanged)."""
    if base not in SECTIONS:
        return cells
    fix = polish_49 if base == "49" else polish_41c
    for c in cells:
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            src = fix(common(src + "\n")).rstrip("\n")   # "\n": blocks at the very end of a cell end with a newline too
            c["source"] = src.splitlines(keepends=True)
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    for word in ("SMOKE", "TRAIN_LIMIT", "UPLOAD_MARGIN", "CURRENT_BEST", "SUB27B_WAIT_FOR", "swa_", "swa=", "fgm_eps", "CMNLI",
                 "NEW_WARM ", "time.sleep"):
        assert word not in code, f"{base}: '{word}' is still in the code"
    out = []
    for c in cells:
        if c["cell_type"] != "code":
            out.append(c)
            continue
        lines = "".join(c["source"]).splitlines(keepends=True)
        body = lines[1:] if lines and lines[0] == ATTRIBUTION else lines
        starts = [0]
        titles = [None]
        for marker, title in SECTIONS[base]:
            at = [i for i, line in enumerate(body) if line.startswith(marker)]
            if not at:
                continue
            assert len(at) == 1, (base, marker)
            if at[0] == 0:
                titles[0] = title
            else:
                starts.append(at[0])
                titles.append(title)
        order = sorted(range(len(starts)), key=lambda k: starts[k])
        starts, titles = [starts[k] for k in order], [titles[k] for k in order]
        for k, (s, title) in enumerate(zip(starts, titles)):
            part = body[s:starts[k + 1] if k + 1 < len(starts) else len(body)]
            while part and not part[-1].strip():
                part = part[:-1]
            if title:
                out.append(cell("markdown", title))
            out.append(cell("code", ATTRIBUTION + "".join(part)))
    used = {m for m, _ in SECTIONS[base]}
    seen = {m for m in used if any(c["cell_type"] == "code" and any(l.startswith(m) for l in "".join(c["source"]).splitlines()) for c in out)}
    assert seen == used, f"{base}: markers not found: {sorted(used - seen)}"
    if base == "49":
        out = move_encoder_section(out, cell)
    return renumber(out)


def move_encoder_section(cells, cell):
    """49: the n-group encoder cells (heading + functions, heading + probabilities) become their own section before
    「組合與驗證」. They only use data defined in sections 1–3, and nothing between their old and new place uses them."""
    text = lambda c: "".join(c["source"])
    first = next(i for i, c in enumerate(cells) if c["cell_type"] == "markdown" and text(c).startswith("### n 組 encoder：模型與訓練函式"))
    block = cells[first:first + 4]
    assert [c["cell_type"] for c in block] == ["markdown", "code", "markdown", "code"] and text(block[2]).startswith("### n 組 encoder 的機率")
    rest = cells[:first] + cells[first + 4:]
    combine = next(i for i, c in enumerate(rest) if c["cell_type"] == "markdown" and text(c).startswith("## ") and "組合與驗證" in text(c))
    users = [text(c) for c in cells[combine:first] if c["cell_type"] == "code"]
    assert not any("new_probs" in u or "train_pair_model" in u for u in users)
    heading = cell("markdown", "## 6. Encoder 分類器：n 組\n\n"
                               "4 個 encoder（RoBERTa-wwm-ext-large、MacBERT-large、Erlangshen-RoBERTa-330M-NLI、Erlangshen-DeBERTa-v2-710M），"
                               "先在 OCNLI 的 entailment／contradiction 上 warm-up 1 epoch，再訓練 CFEVER 2 epoch。")
    return rest[:combine] + [heading] + block + rest[combine:]


def renumber(cells):
    """Number the "## k." section headings 1, 2, 3, ... in order (0 = Kaggle setup stays 0)."""
    k = 0
    for c in cells:
        src = "".join(c["source"])
        m = re.match(r"## (\d+)\. ", src)
        if c["cell_type"] == "markdown" and m and m.group(1) != "0":
            k += 1
            c["source"] = (f"## {k}. " + src[m.end():]).splitlines(keepends=True)
    return cells
