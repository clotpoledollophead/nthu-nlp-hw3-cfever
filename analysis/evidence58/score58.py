# Written with help from Claude (Anthropic), a generative AI assistant.
"""58 step 2 (same as 57 step 2, on 58's sets)
57 step 2 (GPU): score every candidate evidence set with the saved LoRA classifiers of groups W, X, Y (no training).
Prompt, truncation, padding and the 3-way head are the 49 notebook's. Check: the base sets must reproduce each model's cached
dev probabilities (argmax agreement > 0.99), so the classifier is loaded exactly as it was trained.
Usage: CUDA_VISIBLE_DEVICES=0 python analysis/evidence58/score57.py sub24e sub27bX      (one process per GPU)
Output: bert_student_output/data/evidence58/probs_<prefix>_<model>.pt = {split: [tensor(n_sets, 3) per claim]}"""
import glob, os, pickle, sys, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_PREFIX = "<|im_start|>user\n請根據證據判斷敘述。\n證據："
PROMPT_MIDDLE = "\n敘述："
PROMPT_SUFFIX = ("\n選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷\n只回答一個字母。<|im_end|>\n"
                 "<|im_start|>assistant\n<think>\n\n</think>\n\n")
MAXC, MAXQ, BATCH = 512, 128, 32
DIR = Path("bert_student_output/data/evidence58")
data = pickle.load(open(DIR / "sets.pkl", "rb"))
device = torch.device("cuda")

def encode(tok, claims, contexts):
    ids = lambda t: tok.encode(t, add_special_tokens=False)
    p, m, s = ids(PROMPT_PREFIX), ids(PROMPT_MIDDLE), ids(PROMPT_SUFFIX)
    cs = tok(list(contexts), add_special_tokens=False, truncation=True, max_length=MAXC)["input_ids"]
    qs = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAXQ)["input_ids"]
    return [p + c + m + q + s for c, q in zip(cs, qs)]

@torch.no_grad()
def predict(model, tok, seqs):
    base = model.get_base_model()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = torch.empty(len(seqs), 3)
    for st in range(0, len(order), BATCH):
        b = order[st:st + BATCH]
        width = max(len(seqs[i]) for i in b)
        ids = torch.full((len(b), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(b), width), dtype=torch.long)
        for r, i in enumerate(b):
            ids[r, width - len(seqs[i]):] = torch.tensor(seqs[i]); att[r, width - len(seqs[i]):] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = base.model(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state[:, -1]
            out[b] = base.cls_head(h).float().cpu()
    return out.softmax(1)

for prefix in sys.argv[1:]:
    for model_name in [m for m in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B") if os.environ.get("SCORE_MODELS", m.split("/")[-1]) == m.split("/")[-1]]:   # SCORE_MODELS: one model only
        short = model_name.split("/")[-1]
        out_path = DIR / f"probs_{prefix}_{short}.pt"
        if out_path.exists():
            print("already done:", out_path); continue
        t0 = time.time()
        adapter = glob.glob(f"bert_student_output/models/classifiers/{prefix}_{short}_lora_*")
        assert len(adapter) == 1, adapter
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False)
        model = PeftModel.from_pretrained(model, adapter[0]).to(device).eval()
        result = {}
        for sp, items in data.items():
            flat_claims = [x["claim"] for x in items for _ in x["contexts"]]
            flat_ctx = [c for x in items for c in x["contexts"]]
            probs = predict(model, tok, encode(tok, flat_claims, flat_ctx))
            sizes = [len(x["contexts"]) for x in items]
            result[sp] = list(torch.split(probs, sizes))
        cached = glob.glob(f"bert_student_output/cache/cls_probs/cls_probs_{prefix}_{short}_*[!n].pt")
        assert len(cached) == 1, cached
        ref = torch.load(cached[0], map_location="cpu", weights_only=True)["dev"]
        base_dev = torch.stack([r[0] for r in result["dev"]])
        agree = (base_dev.argmax(1) == ref.argmax(1)).float().mean().item()
        print(f"{prefix} {short}: base-set agreement with the cached dev probabilities {agree:.4f}; "
              f"max abs diff {(base_dev - ref.float()).abs().max():.4f}; {(time.time() - t0) / 60:.1f} min", flush=True)
        assert agree > 0.99, "the classifier is not loaded as trained"
        torch.save(result, out_path)
        del model
        torch.cuda.empty_cache()
