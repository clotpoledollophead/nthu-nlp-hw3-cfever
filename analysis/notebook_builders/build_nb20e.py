# Written with help from Claude (Anthropic), a generative AI assistant.
"""Build NLP_HW3_NTHU_115065538_submission20e.ipynb.

Submission 20e: partial-evidence NOT ENOUGH INFO augmentation (MiniCheck-style hard negatives; NEI-CAP's
"related but incomplete" NEI). For train SUPPORTS claims whose gold set spans two or more pages, one page's
gold sentences are removed and the rest kept, labelled NEI. Group N = sub 20's two LoRA mini LLMs retrained
with the same seed on this data (only the NEI augmentation differs from group L), run on submission 20c's
evidence. Final: sub 20's ten members + N, with 20c's evidence.
The parameter, data, training-data and LLM cells are derived from the submission 20 notebook by checked
string edits (sub 20's LLMs load from their caches; train_llm with checkpoints comes from build_nb20d).
Run from the project root:  python analysis/notebook_builders/build_nb20e.py [--force]
"""
import json
import sys
from pathlib import Path

SOURCE = Path("past_notebooks/submission20/NLP_HW3_NTHU_115065538_submission20.ipynb")
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("NLP_HW3_NTHU_115065538_submission20e.ipynb")
src = ["".join(c["source"]) for c in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
PARAM_CELL, DATA_CELL, RECIPE_CELL, LLM_CELL = src[0], src[1], src[2], src[3]
assert "LLM_MEMBERS = [" in PARAM_CELL and "inference_fingerprint" in DATA_CELL and "def build_training" in RECIPE_CELL
assert "def train_llm" in LLM_CELL

# train_llm with resumable checkpoints: taken verbatim from the 20d builder.
D_SRC = Path("analysis/notebook_builders/build_nb20d.py").read_text(encoding="utf-8")
TRAIN_LLM_CKPT = D_SRC[D_SRC.index("def train_llm(model, tok, encoded, targets, answer_ids, lr, seed, ckpt_dir=None):"):]
TRAIN_LLM_CKPT = TRAIN_LLM_CKPT[:TRAIN_LLM_CKPT.index("\n''' + head[TRAIN_END:]")] + "\n"


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---- parameters ----
PARAM_CELL = swap(PARAM_CELL, 'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 減少 GPU 記憶體碎片',
                  'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # 減少 GPU 記憶體碎片\n'
                  'os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")   # 預設用第二張 GPU（submission 20d 用第一張）')
PARAM_CELL = swap(PARAM_CELL, 'UPLOAD_MIN_STRICT = 2292    # 事先固定：strict dev ≥ 2292／3000（17b 的 2277 ＋ 0.005）才上傳',
                  'UPLOAD_MIN_STRICT = 2329    # 事先固定：strict dev ≥ 2329／3000（submission 20c 的 2314＋15）才上傳')
PARAM_CELL = swap(PARAM_CELL, 'EXPERIMENT_TAG = "submission-20"', 'EXPERIMENT_TAG = "submission-20e"')
PARAM_CELL = swap(PARAM_CELL, "import re\n", "import re\nimport shutil\n")
PARAM_CELL = swap(PARAM_CELL, "from peft import LoraConfig, get_peft_model",
                  "from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict")
PARAM_CELL = swap(PARAM_CELL, "LLM_INFER_BATCH = 16",
                  "LLM_INFER_BATCH = 16\nCHECKPOINT_EVERY = 1000   # 每 1,000 個 batch（約 5 分鐘）存一次訓練中的 checkpoint；必須是 LLM_GRAD_ACCUM 的倍數")
PARAM_CELL = swap(PARAM_CELL, 'CACHE_PREFIX = "sub20llm"',
                  'CACHE_PREFIX = "sub20llm"   # L 組（submission 20 的兩個 LLM）：讀取快取\n'
                  'PARTIAL_CACHE_PREFIX = "sub20e"   # N 組（本次）：與 L 組相同的 seed，只有 NEI 資料增強不同\n'
                  'PARTIAL_NEI_MAX = 2000      # 事先固定：「部分證據 → NEI」最多 2,000 筆（實際可用約 1,500 筆，全部使用），其餘 NEI 照舊（移除全部證據）')
PARAM_CELL = swap(PARAM_CELL, 'SMOKE = os.environ.get("SUB20_SMOKE") == "1"', 'SMOKE = os.environ.get("SUB20E_SMOKE") == "1"')
PARAM_CELL = swap(PARAM_CELL, 'TRAIN_LIMIT, EXPERIMENT_TAG, CACHE_PREFIX = 240, "submission-20-smoke", "sub20llmsmoke"',
                  'TRAIN_LIMIT, EXPERIMENT_TAG, PARTIAL_CACHE_PREFIX = 240, "submission-20e-smoke", "sub20esmoke"   # L 組仍讀取完整的快取')
PARAM_CELL = swap(PARAM_CELL, 'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"',
                  'SUB18_SUBMISSION = OUTPUT_DIR / "past_submissions/submission-18/submission-18.csv"\n'
                  '# submission 20／20c 的輸出：在 past_submissions/ 或 bert_student_output/ 皆可\n'
                  'SUB20_SUBMISSION = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20/submission-20.csv",\n'
                  '                                    OUTPUT_DIR / "submission-20.csv") if p.exists())\n'
                  'SUB20C_SUBMISSION = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20c/submission-20c.csv",\n'
                  '                                     OUTPUT_DIR / "submission-20c.csv") if p.exists())\n'
                  'SUB20C_EVIDENCE = next(p for p in (OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json",\n'
                  '                                   OUTPUT_DIR / "submission-20c-evidence.json") if p.exists())')

# ---- data: also load the pages of submission 20c's evidence; build the classifier inputs on 20c's evidence ----
DATA_CELL = swap(DATA_CELL, "for evidence_list in (dev_evidence, test_evidence):",
                 'sub20c_evidence = json.loads(SUB20C_EVIDENCE.read_text(encoding="utf-8"))\n'
                 'assert sub20c_evidence["adopted"], "submission 20c 未採用新證據"\n'
                 'assert sub20c_evidence["dev_ids"] == list(dev_df["id"]) and sub20c_evidence["test_ids"] == list(test_df["id"])\n'
                 'dev_evidence_20c, test_evidence_20c = sub20c_evidence["dev_evidence"], sub20c_evidence["test_evidence"]\n'
                 "for evidence_list in (dev_evidence, test_evidence, dev_evidence_20c, test_evidence_20c):")
DATA_CELL = DATA_CELL.rstrip("\n") + '''
# submission 20c 的證據（第二輪條件式 re-ranker）：N 組在這份證據上推論。
dev_contexts_20c = [build_context(e) for e in dev_evidence_20c]
test_contexts_20c = [build_context(e) for e in test_evidence_20c]
inference_fingerprint_20c = fingerprint("sub20c", list(dev_df["claim"]), dev_contexts_20c, list(test_df["claim"]), test_contexts_20c)
print("submission 20c 的證據與 16b 不同：dev", sum(a != b for a, b in zip(dev_evidence, dev_evidence_20c)),
      "題、test", sum(a != b for a, b in zip(test_evidence, test_evidence_20c)), "題")
'''

# ---- training data: build_training gets partial_nei; the default path (L) is unchanged ----
RECIPE_CELL = swap(RECIPE_CELL, "def build_training(data, ranked_list, verbose=False):",
                   "def build_training(data, ranked_list, verbose=False, partial_nei=False):")
RECIPE_CELL = swap(RECIPE_CELL,
                   '    need = target - counts[label_to_id["NOT ENOUGH INFO"]]\n'
                   '    for i, group in rng.sample(verifiable_sources, min(need, len(verifiable_sources))):\n'
                   '        all_gold = {(item[2], item[3]) for g in data.at[i, "evidence"] for item in g}\n'
                   '        evidence = [e for e in ranked_list[i] if tuple(e) not in all_gold][:EVIDENCE_TOP_K]\n'
                   '        if evidence:\n',
                   '    need = target - counts[label_to_id["NOT ENOUGH INFO"]]\n'
                   '    partial = add_partial_nei(data, ranked_list, supports_sources, add_example, augmentation_counts, need) if partial_nei else 0\n'
                   '    # 下面的 rng 用法與原本完全相同（抽樣筆數不變），因此 refutes 的資料增強不受影響。\n'
                   '    for i, group in rng.sample(verifiable_sources, min(need, len(verifiable_sources))):\n'
                   '        all_gold = {(item[2], item[3]) for g in data.at[i, "evidence"] for item in g}\n'
                   '        evidence = [e for e in ranked_list[i] if tuple(e) not in all_gold][:EVIDENCE_TOP_K]\n'
                   '        if evidence and augmentation_counts["NEI：移除證據"] < need - partial:\n')
RECIPE_CELL = RECIPE_CELL[:RECIPE_CELL.index("if TRAIN_LIMIT:")] + \
    'print("L 組（submission 20）的訓練筆數：", len(cls_claims), collections.Counter(labels[t] for t in cls_targets))\n'

# ---- LLM cell: run twice (L from cache, N new); N predicts on 20c's evidence and on 16b's ----
head, body = LLM_CELL[:LLM_CELL.index("gold_ids = ")], LLM_CELL[LLM_CELL.index("gold_ids = "):]
old_loop = "llm_probs = {}\nfor model_name, learning_rate in LLM_MEMBERS:\n"
assert old_loop in body
pre, loop_body = body.split(old_loop)
loop_body = "\n".join(("    " + line) if line.strip() else line for line in loop_body.splitlines())
for old, new in [("fingerprint(CACHE_PREFIX, model_name", "fingerprint(run_prefix, model_name"),
                 ("SEED, CLS_SEED, cls_claims, cls_contexts, cls_targets)", "SEED, run_seed, run_claims, run_contexts, run_targets)"),
                 ('f"cls_probs_{CACHE_PREFIX}_{short_name}_{fingerprint(train_fp, inference_fingerprint)}.pt"',
                  'f"cls_probs_{run_prefix}_{short_name}_{fingerprint(train_fp, run_inference_fp)}.pt"'),
                 ("torch.manual_seed(CLS_SEED)", "torch.manual_seed(run_seed)"),
                 ('print(f"========== 訓練 {model_name} ==========", flush=True)', 'print(f"========== 訓練 {run_group} 組 {model_name} ==========", flush=True)'),
                 ("train_encoded = encode_prompts(tok, cls_claims, cls_contexts)", "train_encoded = encode_prompts(tok, run_claims, run_contexts)"),
                 ("            model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,\n"
                  "                                                     target_modules=LORA_TARGETS, bias=\"none\", task_type=\"CAUSAL_LM\"))",
                  "            adapter_dir = CLASSIFIER_DIR / f\"{run_prefix}_{short_name}_lora_{train_fp}\"   # 訓練完成的 LoRA adapter\n"
                  "            ckpt_dir = CLASSIFIER_DIR / f\"{run_prefix}_{short_name}_ckpt_{train_fp}\"    # 訓練中的 checkpoint\n"
                  "            trained = (adapter_dir / \"adapter_config.json\").exists()\n"
                  "            if trained:   # 已訓練完成（例如上次在推論時中斷）：直接載入 adapter，不重新訓練\n"
                  "                model = PeftModel.from_pretrained(model, adapter_dir)\n"
                  "                print(\"  載入已訓練完成的 LoRA adapter（跳過訓練）：\", adapter_dir, flush=True)\n"
                  "            else:\n"
                  "                model = get_peft_model(model, LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,\n"
                  "                                                         target_modules=LORA_TARGETS, bias=\"none\", task_type=\"CAUSAL_LM\"))"),
                 ("            model = train_llm(model, tok, train_encoded, cls_targets, answer_ids, learning_rate, CLS_SEED)",
                  "            if not trained:\n"
                  "                ckpt_dir.mkdir(parents=True, exist_ok=True)\n"
                  "                model = train_llm(model, tok, train_encoded, run_targets, answer_ids, learning_rate, run_seed, ckpt_dir)\n"
                  "                model.save_pretrained(adapter_dir)   # 存下 LoRA adapter\n"
                  "                print(\"  已儲存 LoRA adapter：\", adapter_dir, flush=True)"),
                 ('for split, data, ctx in [("dev", dev_df, dev_contexts), ("test", test_df, test_contexts)]}', "for split, data, ctx in run_inputs}"),
                 ("            os.replace(temporary, cache_path)",
                  "            os.replace(temporary, cache_path)\n"
                  "            shutil.rmtree(ckpt_dir, ignore_errors=True)   # 機率已存檔：刪除訓練中的 checkpoint（保留最終 adapter）"),
                 ('print(f"{model_name} 單一模型 dev Accuracy：{accuracy:.4f}")', 'print(f"{run_group} 組 {model_name} 單一模型 dev Accuracy：{accuracy:.4f}")')]:
    loop_body = swap(loop_body, old, new)

TRAIN_START, TRAIN_END = head.index("def train_llm("), head.index("def predict_llm(")
head = head[:TRAIN_START] + TRAIN_LLM_CKPT + "\n" + head[TRAIN_END:]
LLM_CODE = head + pre + '''run_probs = {}
L_INPUTS = [("dev", dev_df, dev_contexts), ("test", test_df, test_contexts)]   # submission 16b／20 的證據
N_INPUTS = [("dev", dev_df, dev_contexts_20c), ("test", test_df, test_contexts_20c),            # submission 20c 的證據（本次）
            ("dev_16b", dev_df, dev_contexts), ("test_16b", test_df, test_contexts)]          # 16b 的證據：與 L 組逐一比較用
LLM_RUNS = [("L", CACHE_PREFIX, CLS_SEED, cls_claims, cls_contexts, cls_targets, inference_fingerprint, L_INPUTS),
            ("N", PARTIAL_CACHE_PREFIX, CLS_SEED, nei_claims, nei_contexts, nei_targets, inference_fingerprint_20c, N_INPUTS)]
for run_group, run_prefix, run_seed, run_claims, run_contexts, run_targets, run_inference_fp, run_inputs in LLM_RUNS:
    llm_probs = run_probs.setdefault(run_group, {})
    for model_name, learning_rate in LLM_MEMBERS:
''' + loop_body + "\n"

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# CFEVER：Submission 20e — 「部分證據 → NEI」資料增強＋submission 20c 的證據

Submission 20c 用第二輪條件式 re-ranker 讓多句證據更常完整進入前 5 句（dev strict 2314／3000，標籤仍是 submission 20 的）。
錯誤大多來自標籤（約 620 題），不是證據。

現有的 NEI 資料增強只有一種：把 supports／refutes claim 的**全部**標準證據句移除，換成其他檢索到的句子（「證據不存在」）。
模型從沒看過「證據相關但不完整」的例子：例如 claim 需要兩個頁面的事實，證據只有其中一個頁面。
文獻指出只用前者訓練的 verifier 遇到後者時，常常誤判成 supports
（Qiu et al., *Evidence Absence Is Not Evidence Insufficiency*, Findings of EMNLP 2026；MiniCheck, EMNLP 2024 以「移除部分證據句」作為 hard negative）。

本次：

1. **新的 NEI 資料增強：部分證據**。取標準證據橫跨兩個以上頁面的 supports 訓練 claim（約 1,500 筆），隨機移除其中一個頁面的標準證據句、保留其餘的，
   再用檢索到的非標準證據句補滿 5 句（不使用被移除頁面的任何句子），標成 NEI；若 claim 的任一組標準證據仍完整則略過。
   只用 supports（refutes 的矛盾可能留在保留的句子裡）、只用跨頁面的證據（同一頁的多句證據常有不必要的句子）。
   其餘 NEI 照舊；三個類別的筆數與 submission 20 相同（各 11,085 筆）；refutes 的資料增強逐筆相同。只用 train。
2. **N 組**：用這份訓練資料、**與 L 組相同的 seed** 重新訓練 submission 20 的兩個 LoRA mini LLM（`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B`），
   因此 N 與 L 只差在 NEI 資料增強。N 組在 submission 20c 的證據上推論（另外也在 16b 的證據上推論，用來與 L 組逐一比較）。LoRA adapter 會存檔。
3. **M 組在 20c 的證據上重新推論**：submission 20c 的標籤全部是在 16b 的證據上預測的；20c 讓 46 個 dev claim 的證據變完整，
   但其中 26 題標籤仍錯（24 題判成 NEI）。encoder 的權重已刪除、L 組沒有存 adapter；submission 20d 的 M 組 adapter 有存檔，
   因此直接載入、在 20c 的證據上推論（不訓練）。
4. **最終預測（事先固定，在看到 M 組於 20c 證據上的結果之前決定）**：submission 20 的十個成員（A、B 兩組 encoder＋L 組）＋M 組＋N 組，
   共十四個成員平均；證據用 submission 20c 的。

為什麼在 strict 上風險小：可驗證的 claim 如果證據不完整，strict 本來就算錯，此時改判 NEI 不會損失分數；
風險在於證據完整的 claim 也被推向 NEI（第 5 節列出「證據完整卻判成 NEI」的題數）。

**事先固定的規則**：strict dev ≥ 2329（submission 20c 的 2314＋15）才上傳。
LLM 只用於分類，皆在 1B 參數以下。
""")

md("""
## 1. 套件與參數

單張 24 GB GPU 即可執行（預設第二張）；N 組兩個 LLM 依序訓練，約 2.5–3 小時；M 組只推論，約 20 分鐘（已有快取則直接讀取）。
**Checkpoint**：訓練中每 1,000 個 batch 與每個 epoch 結束時存一次（`models/classifiers/sub20e_*_ckpt_*`）；中斷後重新執行，會從最後的 checkpoint 接著訓練。
每個模型訓練完存下 LoRA adapter、推論完存下機率快取，已完成的模型不會重做。`SUB20E_SMOKE=1` 是快速測試（N 組只用 240 筆訓練資料）。
""")
code(PARAM_CELL)

md("""
## 2. 資料、排序與證據（讀取快取；另外讀取 submission 20c 的證據）
""")
code(DATA_CELL)

md("""
## 3. 訓練資料

先重建 submission 20 的訓練資料（L 組，檢查 fingerprint 與 submission 18 相同），再加入「部分證據 → NEI」重建一份給 N 組。
""")
code(RECIPE_CELL)

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
partial_state = {"examples": [], "skipped_complete": 0}
def add_partial_nei(data, ranked_list, supports_sources, add_example, augmentation_counts, need):
    """跨頁面標準證據的 supports claim：移除一個頁面的標準證據句、保留其餘的，補上非標準證據句，標成 NEI。回傳新增筆數。"""
    rng = random.Random(SEED + 1)   # 獨立的亂數，不影響 build_training 原本的 rng
    added = 0
    for i, group in supports_sources:
        if added >= min(PARTIAL_NEI_MAX, need):
            break
        pages = list(dict.fromkeys(item[2] for item in group))
        if len(pages) < 2:
            continue
        dropped = rng.choice(pages)
        kept = {(item[2], item[3]) for item in group if item[2] != dropped}
        all_groups = [{(item[2], item[3]) for item in g} for g in data.at[i, "evidence"]]
        if any(g and g <= kept for g in all_groups):   # 仍有一組完整的標準證據：不是 NEI
            partial_state["skipped_complete"] += 1
            continue
        all_gold = set().union(*all_groups)
        rank_of = {tuple(e): r for r, e in enumerate(ranked_list[i])}
        kept_list = [list(k) for k in sorted(kept, key=lambda k: (rank_of.get(k, len(rank_of)), k))][:EVIDENCE_TOP_K]
        others = [e for e in ranked_list[i] if tuple(e) not in all_gold and e[0] != dropped]
        evidence = kept_list + others[:EVIDENCE_TOP_K - len(kept_list)]
        add_example(data.at[i, "claim"], evidence, "NOT ENOUGH INFO")
        augmentation_counts["NEI：部分證據"] += 1
        added += 1
        if len(partial_state["examples"]) < 4:
            partial_state["examples"].append((data.at[i, "claim"], dropped, build_context(evidence)[:160]))
    return added

print("N 組（加入部分證據 → NEI）：")
nei_claims, nei_contexts, nei_targets = build_training(train_df, train_ranked, verbose=True, partial_nei=True)
print("因仍有完整的標準證據而略過：", partial_state["skipped_complete"])
for claim, dropped, context in partial_state["examples"]:
    print("  ", claim, "｜移除頁面：", dropped, "｜證據：", context, "…")
# 檢查：除了 NEI 的資料增強之外，N 組的訓練資料與 L 組逐筆相同（原始資料與 refutes 資料增強）。
same_l = collections.Counter((c, x, t) for c, x, t in zip(cls_claims, cls_contexts, cls_targets) if t != label_to_id["NOT ENOUGH INFO"])
same_n = collections.Counter((c, x, t) for c, x, t in zip(nei_claims, nei_contexts, nei_targets) if t != label_to_id["NOT ENOUGH INFO"])
assert same_l == same_n, "N 組的 supports／refutes 資料應與 L 組相同"
print("N 組的 supports／refutes 訓練資料與 L 組逐筆相同。")
if TRAIN_LIMIT:
    picked = random.Random(SEED).sample(range(len(nei_claims)), TRAIN_LIMIT)
    nei_claims, nei_contexts, nei_targets = ([column[j] for j in picked] for column in (nei_claims, nei_contexts, nei_targets))
print("N 組訓練筆數：", len(nei_claims), collections.Counter(labels[t] for t in nei_targets))
''')

md("""
## 4. Mini LLM 分類器（L 組讀取快取、N 組新訓練）

Prompt、LoRA 與訓練設定都與 submission 20 相同（A／B／C 選擇題、LoRA rank 16、lr 2e-4、2 epochs、seed 相同）。
L 組的 fingerprint 與 submission 20 相同，直接讀取機率快取；N 組只換了訓練資料中的 NEI 資料增強，訓練後存下 LoRA adapter，
並在 submission 20c 的證據（`dev`、`test`）與 16b 的證據（`dev_16b`、`test_16b`）上各推論一次。
""")
code(LLM_CODE)

M_CELL = '''
# Written with help from Claude (Anthropic), a generative AI assistant.
# M 組：submission 20d 存下的兩個 LoRA adapter（換實體資料增強、seed 2033），只推論、不訓練。
# 在 20c 的證據（dev、test）上推論；另外在 16b 的證據（dev_16b）上推論，核對能重現 20d 的機率快取。
m_probs = {}
for model_name, _ in LLM_MEMBERS:
    short_name = model_name.split("/")[-1]
    adapters = sorted(glob.glob(str(CLASSIFIER_DIR / f"sub20d_{short_name}_lora_*")))
    assert len(adapters) == 1, adapters
    adapter_dir = Path(adapters[0])
    cache_path = PROBS_DIR / f"cls_probs_sub20dx20c_{short_name}_{fingerprint(adapter_dir.name, inference_fingerprint_20c)}.pt"
    if cache_path.exists():
        m_probs[model_name] = torch.load(cache_path, map_location="cpu", weights_only=True)
        print("讀取 fingerprint 相同的預測機率：", cache_path.name)
    else:
        started = time.time()
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device)
        model = PeftModel.from_pretrained(model, adapter_dir)
        answer_ids = torch.tensor([tok.encode(letter, add_special_tokens=False)[0] for letter in "ABC"], device=device)
        m_probs[model_name] = {split: predict_llm(model, tok, encode_prompts(tok, data["claim"], ctx), answer_ids)
                               for split, data, ctx in [("dev", dev_df, dev_contexts_20c), ("test", test_df, test_contexts_20c),
                                                        ("dev_16b", dev_df, dev_contexts)]}
        temporary = cache_path.with_suffix(".tmp")
        torch.save(m_probs[model_name], temporary)
        os.replace(temporary, cache_path)
        print(f"  已儲存 {cache_path.name}；{(time.time() - started) / 60:.1f} 分鐘", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    old = glob.glob(str(PROBS_DIR / f"cls_probs_sub20d_{short_name}_*.pt"))
    assert len(old) == 1, old
    agree = (torch.load(old[0], map_location="cpu", weights_only=True)["dev"].argmax(1) == m_probs[model_name]["dev_16b"].argmax(1)).float().mean().item()
    assert agree > 0.99, f"{model_name}：重新載入的 adapter 與 20d 的快取只有 {agree:.4f} 相同"
    accuracy = (m_probs[model_name]["dev"].argmax(1) == gold_ids).float().mean().item()
    print(f"M 組 {model_name}：16b 證據上與 20d 快取的預測相同 {agree:.4f}；20c 證據上 dev Accuracy {accuracy:.4f}")
'''

md("""
## 4b. M 組（submission 20d 的 LoRA adapter）在 20c 的證據上重新推論

Submission 20c 的標籤全部是在 16b 的證據上預測的。20c 讓 46 個 dev claim 的證據變完整，其中 26 題標籤仍然錯（24 題判成 NEI）：
這些標籤是在不完整的證據上預測的。encoder 的權重已刪除、L 組的 adapter 沒有存檔，無法重新推論；
20d 的 M 組 adapter 有存檔，因此在 20c 的證據上重新推論（不訓練，約 20 分鐘），讓更多成員看到新的證據。
""")
code(M_CELL)

md("""
## 5. 彙整與驗證

| 組合 | 證據 | 說明 |
|---|---|---|
| A＋B＋L（對照） | 20c | submission 20c，strict 2314 |
| **A＋B＋L＋M＋N（本次，事先固定）** | 20c | 十四個成員平均；M、N 在 20c 的證據上推論 |
| A＋B＋L＋N | 20c | 第一版設計（M 組加入前） |
| A＋B＋L＋M | 20c | 只加 M 組（20d 的 adapter 在 20c 證據上） |
| A＋B＋N（以 N 取代 L） | 20c | 只差 NEI 資料增強 |
| M＋N | 20c | 只用看過 20c 證據的成員 |
| N 組單獨 | 20c | |
| A＋B＋L＋M＋單一 N 成員 | 20c | 每個 N 成員各自的貢獻 |
| A＋B＋L | 16b | submission 20，strict 2296 |
| A＋B＋N、A＋B＋L＋N | 16b | 只換證據以外的部分：資料增強本身的效果 |

另外列出：20c 讓證據變完整的 46 題中標籤正確的題數；證據完整卻判成 NEI 的 supports／refutes 題數（風險）、NEI 的 recall，以及證據不完整的可驗證 claim 判成 NEI 的題數（不影響 strict）。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
def load_probs(path):
    return torch.load(path, map_location="cpu", weights_only=True)

def reconstructed(base_prefix, update_prefix):
    """submission 15 證據上的機率，第二跳改變證據的 claim 換成重新推論的結果（16b／17b 的快取）。"""
    out = {}
    for model_name, _ in REF_MODELS:
        short = model_name.split("/")[-1]
        base, update = (glob.glob(str(PROBS_DIR / f"cls_probs_{p}_{short}_*.pt")) for p in (base_prefix, update_prefix))
        assert len(base) == 1 and len(update) == 1, (base, update)
        probs, updates = load_probs(base[0]), load_probs(update[0])
        out[model_name] = {}
        for split in ("dev", "test"):
            out[model_name][split] = probs[split].clone()
            out[model_name][split][changed_idx[split]] = updates[split]
    return out

group_probs = {"A": reconstructed("sub15", "sub16b"), "B": reconstructed("sub15r", "sub17b"), "L": run_probs["L"], "N": run_probs["N"], "M": m_probs,
               "n": {name: {"dev": p["dev_16b"], "test": p["test_16b"]} for name, p in run_probs["N"].items()}}   # n：N 組在 16b 證據上
def members(groups, split, drop=()):
    return [probs[split] for g in groups for name, probs in group_probs[g].items() if (g, name) not in drop]
def group_mean(groups, split, drop=()):
    return torch.stack(members(groups, split, drop)).mean(0)
def to_labels(p):
    return [labels[i] for i in p.argmax(1).tolist()]

sub20_csv, sub20c_csv = pd.read_csv(SUB20_SUBMISSION), pd.read_csv(SUB20C_SUBMISSION)
assert to_labels(group_mean("ABL", "test")) == sub20_csv["predicted_label"].tolist() == sub20c_csv["predicted_label"].tolist(), \\
    "A＋B＋L 無法重現 submission-20.csv／20c.csv 的標籤"
print("A＋B＋L 重現 submission-20.csv 與 submission-20c.csv 的全部 6,000 個標籤。")

def complete_evidence(evidence_lists):
    return torch.tensor([
        row.label.upper() == "NOT ENOUGH INFO" or any(
            {(item[2], item[3]) for item in group} <= set(map(tuple, evidence_lists[i][:5])) for group in row.evidence)
        for i, row in enumerate(dev_df.itertuples())])
evidence_found = {"16b": complete_evidence(dev_evidence), "20c": complete_evidence(dev_evidence_20c)}
verifiable = gold_ids != 2
newly_complete = evidence_found["20c"] & ~evidence_found["16b"]   # 20c 讓證據變完整的 claim（46 題）

def summary(dev_p, found):
    pred = dev_p.argmax(1)
    hit = (pred == gold_ids) & found
    return hit, {"accuracy": (pred == gold_ids).float().mean().item(), "strict_hits": int(hit.sum()), "cfever": hit.float().mean().item(),
                 "predicted_counts": torch.bincount(pred, minlength=3).tolist(),
                 "recall_by_class": {l: ((pred == gold_ids) & (gold_ids == i)).sum().item() / (gold_ids == i).sum().item()
                                     for i, l in enumerate(labels)},
                 "verifiable_complete_to_nei": int((verifiable & found & (pred == 2)).sum()),
                 "verifiable_incomplete_to_nei": int((verifiable & ~found & (pred == 2)).sum()),
                 "nei_to_refutes": int(((gold_ids == 2) & (pred == 1)).sum()), "nei_to_supports": int(((gold_ids == 2) & (pred == 0)).sum())}

metrics = {"members_dev_accuracy": {}}
print("單一模型 dev Accuracy（N 組：20c 證據／16b 證據）：")
for g in "ABLMN":
    for model_name, probs in group_probs[g].items():
        accuracy = (probs["dev"].argmax(1) == gold_ids).float().mean().item()
        metrics["members_dev_accuracy"][f"{g}:{model_name}"] = accuracy
        extra = ""
        if g == "N":
            accuracy_16b = (probs["dev_16b"].argmax(1) == gold_ids).float().mean().item()
            metrics["members_dev_accuracy"][f"N(16b):{model_name}"] = accuracy_16b
            extra = f" ／ {accuracy_16b:.4f}"
        print(f"  {g}  {model_name:46s} {accuracy:.4f}{extra}")

PRIMARY, CONTROL = "submission 20e（本次，A＋B＋L＋M＋N，20c 證據）", "submission 20c（對照，A＋B＋L，20c 證據）"
CONTROL_16B = "submission 20（A＋B＋L，16b 證據）"
n_names = list(group_probs["N"])
arms = {CONTROL: ("ABL", (), "20c"), PRIMARY: ("ABLMN", (), "20c"),
        "A＋B＋L＋N（第一版設計），20c 證據": ("ABLN", (), "20c"), "A＋B＋L＋M（20d 的 adapter 在 20c 證據上），20c 證據": ("ABLM", (), "20c"),
        "A＋B＋N（以 N 取代 L），20c 證據": ("ABN", (), "20c"), "M＋N（只有看過 20c 證據的成員），20c 證據": ("MN", (), "20c"),
        "N 組單獨，20c 證據": ("N", (), "20c")}
for name in n_names:
    arms[f"A＋B＋L＋M＋N:{name.split('/')[-1]}，20c 證據"] = ("ABLMN", tuple(("N", other) for other in n_names if other != name), "20c")
arms.update({CONTROL_16B: ("ABL", (), "16b"), "A＋B＋N（以 N 取代 L），16b 證據": ("ABn", (), "16b"),
             "A＋B＋L＋N，16b 證據": ("ABLn", (), "16b")})
hits = {}
for name, (groups, drop, ev) in arms.items():
    hits[name], metrics[name] = summary(group_mean(groups, "dev", drop), evidence_found[ev])
    m, r = metrics[name], metrics[name]["recall_by_class"]
    print(f"{name}: Accuracy {m['accuracy']:.4f}  CFEVER {m['cfever']:.4f} ({m['strict_hits']}/3000)  "
          f"recall S/R/N {r['supports']:.3f}/{r['refutes']:.3f}/{r['NOT ENOUGH INFO']:.3f}  "
          f"證據完整→NEI {m['verifiable_complete_to_nei']}  證據不完整→NEI {m['verifiable_incomplete_to_nei']}  "
          f"NEI→refutes {m['nei_to_refutes']}  NEI→supports {m['nei_to_supports']}")
assert metrics[CONTROL]["strict_hits"] == 2314, "對照組應為 submission 20c 的 2314 題"
assert metrics[CONTROL_16B]["strict_hits"] == 2296, "submission 20 應為 2296 題"
for name, (_, _, ev) in arms.items():
    base = CONTROL if ev == "20c" else CONTROL_16B
    if name != base:
        metrics[name]["strict_fixed_vs_control"] = int((hits[name] & ~hits[base]).sum())
        metrics[name]["strict_broken_vs_control"] = int((hits[base] & ~hits[name]).sum())
    if ev == "20c":
        metrics[name]["newly_complete_label_right"] = int((hits[name] & newly_complete).sum())
print("20c 讓證據變完整的", int(newly_complete.sum()), "題中標籤正確：", {name: metrics[name]["newly_complete_label_right"] for name in arms if arms[name][2] == "20c"})
print(f"{PRIMARY} 相對 submission 20c：strict 修正 {metrics[PRIMARY]['strict_fixed_vs_control']} 題、變錯 {metrics[PRIMARY]['strict_broken_vs_control']} 題")

upload = metrics[PRIMARY]["strict_hits"] >= UPLOAD_MIN_STRICT
metrics["upload"] = bool(upload)
print(f"提交規則（A＋B＋L＋M＋N strict ≥ {UPLOAD_MIN_STRICT}）：", f"上傳 {EXPERIMENT_TAG}.csv" if upload else "未達標，保留 submission 20c")
dev_probs, test_probs = group_mean("ABLMN", "dev"), group_mean("ABLMN", "test")
dev_predictions, test_predictions = to_labels(dev_probs), to_labels(test_probs)
confusion = pd.crosstab(pd.Series([labels[i] for i in gold_ids.tolist()], name="標準"),
                        pd.Series(dev_predictions, name="預測")).reindex(index=labels, columns=labels, fill_value=0)
print(confusion)
metrics["confusion_gold_rows"] = {gold: confusion.loc[gold].to_dict() for gold in labels}
''')

md("""
## 6. 產生 submission.csv

證據與 submission 20c 相同；NEI 的證據欄為空。先檢查 A＋B＋L 的標籤＋20c 證據能逐字重現 `submission-20c.csv`，
再列出與 submission 20c 不同的標籤數（真實題／樣板題分開）。
""")

code('''
# Written with help from Claude (Anthropic), a generative AI assistant.
sample_submission = pd.read_csv("sample_submission.csv")
synthetic = (test_df["id"] >= 32000).to_numpy()
def make_submission(predictions):
    return pd.DataFrame({
        "id": test_df["id"],
        "predicted_label": predictions,
        "predicted_evidence": [json.dumps([] if label == "NOT ENOUGH INFO" else evidence, ensure_ascii=False)
                               for label, evidence in zip(predictions, test_evidence_20c)],
    })
assert make_submission(to_labels(group_mean("ABL", "test"))).equals(sub20c_csv), "A＋B＋L＋20c 證據無法重現 submission-20c.csv"
print("A＋B＋L 的標籤＋20c 證據逐字重現 submission-20c.csv。")
submission = make_submission(test_predictions)
assert list(submission.columns) == list(sample_submission.columns)
assert submission["id"].tolist() == sample_submission["id"].tolist() == sub20c_csv["id"].tolist()
output = OUTPUT_DIR / f"{EXPERIMENT_TAG}.csv"
submission.to_csv(output, index=False, encoding="utf-8")
different = (submission["predicted_label"] != sub20c_csv["predicted_label"]).to_numpy()
metrics["test"] = {"file": output.name, "labels_changed_vs_sub20c_real": int(different[~synthetic].sum()),
                   "labels_changed_vs_sub20c_synthetic": int(different[synthetic].sum()),
                   "real_half_predicted": submission.loc[~synthetic, "predicted_label"].value_counts().to_dict()}
print(output, "｜與 submission 20c 不同的標籤：真實題", metrics["test"]["labels_changed_vs_sub20c_real"],
      "、樣板題", metrics["test"]["labels_changed_vs_sub20c_synthetic"], "｜真實題預測分布：", metrics["test"]["real_half_predicted"])
(OUTPUT_DIR / f"{EXPERIMENT_TAG}-dev-diagnostics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print("已儲存", f"{EXPERIMENT_TAG}-dev-diagnostics.json")
''')

md("""
# Report — Submission 20e

Your Kaggle username: **kaiserskoolaid**

Your public leaderboard score: **待填**

**方法**：證據沿用 submission 20c（第二輪條件式 re-ranker）。分類器在 submission 20 的十個成員（八個 encoder＋兩個 LoRA mini LLM）之外，
新增 N 組兩個 LoRA mini LLM（`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3-0.6B`，與 L 組相同 seed），訓練資料加入「部分證據 → NEI」的資料增強
（跨頁面的標準證據移除一個頁面）；並載入 submission 20d 的 M 組 LoRA adapter。M、N 在 20c 的證據上推論。最終預測為十四個成員的平均。

**結果**：見第 5 節的輸出與 `bert_student_output/submission-20e-dev-diagnostics.json`；摘要記錄在 `EXPERIMENT_LOG.md`。

## References

- Lin et al., *CFEVER: A Chinese Fact Extraction and VERification Dataset*, AAAI 2024（資料集）。
- Qiu, Han & Huang, *Evidence Absence Is Not Evidence Insufficiency: Diagnosing NEI Construction Artifacts in Fact Verification*, Findings of EMNLP 2026, arXiv:2605.26663（「證據不存在」與「證據不足」兩種 NEI 的差別）。
- Tang, Laban & Durrett, *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*, EMNLP 2024, arXiv:2404.10774（移除部分證據句作為 hard negative）。
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022；Hugging Face `peft` 套件。
- Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388；模型 `Qwen/Qwen3-0.6B`、`Qwen/Qwen3.5-0.8B`（Apache-2.0，由 Hugging Face 在程式中下載）。
- Encoder（只讀取先前的機率快取）：`hfl/chinese-roberta-wwm-ext-large`、`hfl/chinese-macbert-large`、
  `IDEA-CCNL/Erlangshen-Roberta-330M-NLI`、`IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese`；
  證據 re-ranker（只讀取 submission 20c 的證據檔）：`Qwen/Qwen3-Reranker-0.6B`。

## Generative AI Usage Statement

本 notebook 由 Claude（Anthropic，透過 Claude Code）協助設計與撰寫；各程式格開頭已標示。
資料增強流程沿用 submission 15–20 的程式並加入「部分證據 → NEI」規則。mini LLM（Qwen）是分類模型的一部分，參數量皆小於 1B。
""")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3.11 (nlp-hw3)", "language": "python", "name": "nlp-hw3"},
                                         "language_info": {"name": "python", "file_extension": ".py"}}, "nbformat": 4, "nbformat_minor": 4}
if OUT.exists() and "--force" not in sys.argv:
    raise SystemExit(f"{OUT} already exists; pass --force to overwrite")
OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", OUT, "cells:", len(cells))
