# Written with help from Claude (Anthropic), a generative AI assistant.
"""56: LLM members from other Chinese-strong pretraining families, trained like groups W / X. Fixed before results:
  SUB56_MODEL=ernie   -> baidu/ERNIE-4.5-0.3B-PT (0.36B)      groups E (W's data) / EX (X / Y's data)
  SUB56_MODEL=hunyuan -> tencent/Hunyuan-0.5B-Instruct (0.5B) groups U (W's data) / UX (X / Y's data)
Recipe = the Qwen H/W recipe: LoRA r16 / alpha 32 / dropout 0.05 on all linear layers + a trainable 3-way head initialised
from the 'A' 'B' 'C' token rows of the output layer; 1 epoch OCNLI warm-up (entailment / contradiction), then 2 CFEVER epochs;
lr 2e-4, linear schedule with 10% warm-up, batch 4 x accumulation 4, grad clip 1.0, fp32 weights with bf16 autocast, seed 2030.
Prompt = the Qwen groups' question inside the model's own chat template (thinking off where the template supports it).
Evidence cut at 512 tokens and the claim at 128; left padding, read at the last position.
Input: the pickle dumped from the 49 Kaggle notebook (W's and X's training data, OCNLI, dev / test inputs).
Output: bert_student_output/cache/cls_probs/cls_probs_sub56<GROUP>_<model>_<fingerprint>.pt  ({"dev": [3000, 3], "test": [6000, 3]}).
Usage: SUB56_MODEL=ernie SUB56_DATA=w python analysis/llm56/train_llm56.py INPUTS.pkl      (SUB56_SMOKE=1 for a short smoke test)"""
import hashlib, json, math, os, pickle, random, sys, time
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

MODELS = {"ernie": ("baidu/ERNIE-4.5-0.3B-PT", "b565cf6caebd", "E"), "hunyuan": ("tencent/Hunyuan-0.5B-Instruct", "2359fb220c01", "U")}
SMOKE = os.environ.get("SUB56_SMOKE") == "1"
REPO, REV_PREFIX, LETTER = MODELS[os.environ.get("SUB56_MODEL", "ernie")]
DATA = os.environ.get("SUB56_DATA", "w")
GROUP = LETTER if DATA == "w" else LETTER + "X"
SEED, LR, EPOCHS, WARM_EPOCHS, BS, GA, MAXC, MAXQ = 2030, 2e-4, 2, 1, 4, 4, 512, 128
QUESTION = "請根據證據判斷敘述。\n證據：\x00\n敘述：\x01\n選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷\n只回答一個字母。"
OUT = Path("bert_student_output/cache/cls_probs")
D = pickle.load(open(sys.argv[1], "rb"))
dev_ = torch.device("cuda")

path = snapshot_download(REPO)   # downloaded in code (Hugging Face); the commit is checked below
revision = Path(path).name
assert revision.startswith(REV_PREFIX), (REPO, revision)
tok = AutoTokenizer.from_pretrained(path)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
chat = tok.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
PREFIX, rest = chat.split("\x00")
MIDDLE, SUFFIX = rest.split("\x01")
print("prompt:", repr(PREFIX), "| CONTEXT |", repr(MIDDLE), "| CLAIM |", repr(SUFFIX), flush=True)
ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
P, M, Q = ids(PREFIX), ids(MIDDLE), ids(SUFFIX)

def enc(claims, contexts):
    cs = tok(list(contexts), add_special_tokens=False, truncation=True, max_length=MAXC)["input_ids"]
    qs = tok(list(claims), add_special_tokens=False, truncation=True, max_length=MAXQ)["input_ids"]
    return [P + c + M + q + Q for c, q in zip(cs, qs)]

train, warm = (D["train"] if DATA == "w" else D["train_x"]), D["ocnli_train"]   # train = (claims, contexts, targets); ocnli = (premise, hypothesis, target)
if SMOKE:
    train, warm = tuple(c[:240] for c in train), tuple(c[:240] for c in warm)
short = REPO.split("/")[-1]
fp = hashlib.sha256(json.dumps([f"sub56{GROUP}", REPO, revision, SEED, LR, EPOCHS, WARM_EPOCHS, BS, GA, MAXC, MAXQ, PREFIX, MIDDLE, SUFFIX,
                                train, warm, D["dev"], D["test"]], ensure_ascii=False).encode()).hexdigest()[:12]
cache = OUT / f"cls_probs_sub56{'smoke' if SMOKE else ''}{GROUP}_{short}_{fp}.pt"
if cache.exists():
    print("already done:", cache); sys.exit(0)
t0 = time.time()
E = {"train": enc(train[0], train[1]), "warm": enc(warm[1], warm[0]), "ocnli_dev": enc(D["ocnli_dev"][1], D["ocnli_dev"][0]),
     "dev": enc(*D["dev"]), "test": enc(*D["test"])}
if SMOKE:
    for k in ("ocnli_dev", "dev", "test"):
        E[k] = E[k][:64]
print(f"encoded in {time.time() - t0:.0f}s; train mean len {sum(map(len, E['train'])) / len(E['train']):.0f}, max {max(map(len, E['train']))}", flush=True)

torch.manual_seed(SEED); random.seed(SEED)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
n_params = sum(p.numel() for p in model.parameters())
assert n_params < 1_000_000_000, n_params
letters = [ids(x) for x in "ABC"]
assert all(len(x) == 1 for x in letters), letters
model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False)
with torch.no_grad():
    model.cls_head.weight.copy_(model.lm_head.weight[[x[0] for x in letters]])
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", bias="none",
                                         modules_to_save=["cls_head"], exclude_modules=["cls_head", "lm_head"]))
model.to(dev_)
base = model.base_model.model
print(f"{REPO} @ {revision[:12]}: {n_params:,} parameters; trainable {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

def batch_logits(seqs):
    width = max(len(s) for s in seqs)
    ids_ = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long, device=dev_)
    att = torch.zeros((len(seqs), width), dtype=torch.long, device=dev_)
    for r, s in enumerate(seqs):   # left padding: the last position is the answer position
        ids_[r, width - len(s):] = torch.tensor(s, device=dev_)
        att[r, width - len(s):] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = base.model(input_ids=ids_, attention_mask=att).last_hidden_state[:, -1]
        return base.cls_head(h).float()

def train_run(seqs, targets, epochs, seed):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    bpe = math.ceil(len(seqs) / BS); total = epochs * math.ceil(bpe / GA)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    order, rng = list(range(len(seqs))), random.Random(seed)
    for ep in range(epochs):
        model.train(); rng.shuffle(order); opt.zero_grad(); tot, t1 = 0.0, time.time()
        for step, st in enumerate(range(0, len(order), BS), start=1):
            b = order[st:st + BS]
            loss = torch.nn.functional.cross_entropy(batch_logits([seqs[i] for i in b]), torch.tensor([targets[i] for i in b], device=dev_))
            (loss / GA).backward(); tot += loss.item()
            if step % GA == 0 or step == bpe:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); sch.step()
            if step % 1000 == 0 or (SMOKE and step % 20 == 0):
                print(f"  epoch {ep + 1} step {step}/{bpe} loss {tot / step:.4f} ({(time.time() - t1) / step:.3f}s/batch)", flush=True)
        print(f"  epoch {ep + 1} done, loss {tot / max(step, 1):.4f}, {(time.time() - t1) / 60:.1f} min", flush=True)

@torch.no_grad()
def predict(seqs):
    model.eval(); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); out = torch.empty(len(seqs), 3)
    for st in range(0, len(order), 16):
        b = order[st:st + 16]; out[b] = batch_logits([seqs[i] for i in b]).cpu()
    return out.softmax(1)

print(f"OCNLI warm-up: {len(E['warm'])} pairs, {WARM_EPOCHS} epoch", flush=True)
train_run(E["warm"], list(warm[2]), WARM_EPOCHS, SEED)
od = D["ocnli_dev"][2][:len(E["ocnli_dev"])]
print("OCNLI dev accuracy after warm-up: %.4f" % (predict(E["ocnli_dev"]).argmax(1) == torch.tensor(od)).float().mean().item(), flush=True)
print(f"CFEVER: {len(E['train'])} examples, {EPOCHS} epochs", flush=True)
train_run(E["train"], list(train[2]), EPOCHS, SEED)
probs = {"dev": predict(E["dev"]), "test": predict(E["test"])}
gold = torch.tensor(D["gold"][:len(E["dev"])])
print(f"{GROUP} dev accuracy: %.4f" % (probs["dev"].argmax(1) == gold).float().mean().item(), flush=True)
OUT.mkdir(parents=True, exist_ok=True); tmp = cache.with_suffix(".tmp"); torch.save(probs, tmp); os.replace(tmp, cache)
print("saved", cache, f"| total {(time.time() - t0) / 60:.1f} min")
