# Written with help from Claude (Anthropic), a generative AI assistant.
"""64 step 2 (GPU): re-read with the saved LLM members of groups M, H, P, W, X, Y (no training).
Prompt / truncation / padding as the notebooks (score57's code). M (sub20d) answers with the A/B/C rows of lm_head;
the others use their saved cls_head. Gate: each member's dev predictions on the 20c base contexts must agree > 0.99
with its cached dev probabilities; otherwise it is not used.
Usage: CUDA_VISIBLE_DEVICES=0 python analysis/evidence64/score64.py M H P      (one process per GPU)
Output: bert_student_output/data/evidence64/probs_<group>_<model>.pt = {"dev_base": (3000,3), "dev_new": {i: (3,)}, "test_new": {i: (3,)}}"""
import glob, pickle, sys, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_PREFIX = "<|im_start|>user\n請根據證據判斷敘述。\n證據："
PROMPT_MIDDLE = "\n敘述："
PROMPT_SUFFIX = ("\n選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷\n只回答一個字母。<|im_end|>\n"
                 "<|im_start|>assistant\n<think>\n\n</think>\n\n")
MAXC, MAXQ, BATCH = 512, 128, 32
GROUPS = {"M": ("sub20d", "sub20dx20c"), "H": ("sub21c", "sub21c"), "P": ("sub22", "sub22"),
          "W": ("sub24e", "sub24e"), "X": ("sub27bX", "sub27bX"), "Y": ("sub27bY", "sub27bY")}
DIR = Path("bert_student_output/data/evidence64")
S = pickle.load(open(DIR / "sets.pkl", "rb"))
device = torch.device("cuda")

def encode(tok, claims, contexts):
    ids = lambda t: tok.encode(t, add_special_tokens=False)
    p, m, s = ids(PROMPT_PREFIX), ids(PROMPT_MIDDLE), ids(PROMPT_SUFFIX)
    cs = tok(list(contexts), add_special_tokens=False, truncation=True, max_length=MAXC)["input_ids"]
    qs = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAXQ)["input_ids"]
    return [p + c + m + q + s for c, q in zip(cs, qs)]

@torch.no_grad()
def predict(model, tok, seqs, head):
    base = model.get_base_model()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = torch.empty(len(seqs), 3)
    for st in range(0, len(order), BATCH):
        b = order[st:st + BATCH]; width = max(len(seqs[i]) for i in b)
        ids = torch.full((len(b), width), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(b), width), dtype=torch.long)
        for r, i in enumerate(b):
            ids[r, width - len(seqs[i]):] = torch.tensor(seqs[i]); att[r, width - len(seqs[i]):] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = base.model(input_ids=ids.to(device), attention_mask=att.to(device)).last_hidden_state[:, -1]
            out[b] = head(base, h).float().cpu()
    return out.softmax(1)

for g in sys.argv[1:]:
    adapter_prefix, cache_prefix = GROUPS[g]
    for model_name in ("Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B"):
        short = model_name.split("/")[-1]; out_path = DIR / f"probs_{g}_{short}.pt"
        if out_path.exists():
            print("already done:", out_path); continue
        t0 = time.time()
        adapter = glob.glob(f"bert_student_output/models/classifiers/{adapter_prefix}_{short}_lora_*"); assert len(adapter) == 1, adapter
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None: tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        if g == "M":
            aid = [tok.encode(c, add_special_tokens=False) for c in "ABC"]; assert all(len(x) == 1 for x in aid)
            aid = torch.tensor([x[0] for x in aid], device=device)
            head = lambda base, h: base.lm_head(h)[:, aid]
        else:
            model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False)
            head = lambda base, h: base.cls_head(h)
        model = PeftModel.from_pretrained(model, adapter[0]).to(device).eval()
        d, t = S["dev"], S["test"]
        dn, tn = sorted(d["new"]), sorted(t["new"])
        allc = [d["claims"][i] for i in range(3000)] + [d["claims"][i] for i in dn] + [t["claims"][i] for i in tn]
        allx = d["base"] + [d["new"][i] for i in dn] + [t["new"][i] for i in tn]
        pr = predict(model, tok, encode(tok, allc, allx), head)
        res = {"dev_base": pr[:3000], "dev_new": dict(zip(dn, pr[3000:3000 + len(dn)])), "test_new": dict(zip(tn, pr[3000 + len(dn):]))}
        cached = glob.glob(f"bert_student_output/cache/cls_probs/cls_probs_{cache_prefix}_{short}_*[!n].pt"); assert len(cached) == 1, cached
        ref = torch.load(cached[0], map_location="cpu", weights_only=True)["dev"]
        agree = (res["dev_base"].argmax(1) == ref.argmax(1)).float().mean().item()
        res["agree"] = agree
        print(f"{g} {adapter_prefix} {short}: base agreement {agree:.4f}; max abs diff {(res['dev_base'] - ref.float()).abs().max():.4f}; "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        torch.save(res, out_path)
        del model; torch.cuda.empty_cache()
