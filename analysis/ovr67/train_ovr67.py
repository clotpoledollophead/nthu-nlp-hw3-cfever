# Written with help from Claude (Anthropic), a generative AI assistant.
"""67: one-vs-rest LoRA classifier (the user's idea: one adapter per label). Fixed before results (EXPERIMENT_LOG "67 setup"):
Recipe = group X's Qwen3.5-0.8B member exactly (W recipe: LoRA r16 / alpha 32 / dropout 0.05 on all linear layers, trainable
head, 1 epoch no-neutral OCNLI warm-up, 2 CFEVER epochs, lr 2e-4, batch 4 x accum 4, seed 2030, X's training data, same A/B/C
prompt), except the head: 2 outputs (rest / this class) instead of 3, initialised from the mean of the other two letters' rows and
this class's letter row. Targets: CFEVER y = (label == OVR_CLASS); OCNLI y = (target == OVR_CLASS) (entailment 0, contradiction 1).
Input: the pickle dumped from the 49 Kaggle notebook (bert_student_output/data/rwkv54/rwkv_inputs.pkl, as in 54 / 56).
Output: bert_student_output/data/ovr67/ovr67_c<k>_<fingerprint>.pt = {"dev": [3000], "test": [6000]} P(this class).
Usage: OVR_CLASS=1 CUDA_VISIBLE_DEVICES=0 python analysis/ovr67/train_ovr67.py INPUTS.pkl   (OVR_SMOKE=1 for a smoke test)"""
import hashlib, json, math, os, pickle, random, sys, time
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

SMOKE = os.environ.get("OVR_SMOKE") == "1"
K = int(os.environ["OVR_CLASS"]); assert K in (0, 1, 2)
REPO, REV_PREFIX = "Qwen/Qwen3.5-0.8B", "2fc06364715b"
SEED, LR, EPOCHS, WARM_EPOCHS, BS, GA, MAXC, MAXQ = 2030, 2e-4, 2, 1, 4, 4, 512, 128
QUESTION = "請根據證據判斷敘述。\n證據：\x00\n敘述：\x01\n選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷\n只回答一個字母。"
OUT = Path("bert_student_output/data/ovr67")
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

train, warm = D["train_x"], D["ocnli_train"]
train = (train[0], train[1], [int(t == K) for t in train[2]]); warm = (warm[0], warm[1], [int(t == K) for t in warm[2]])   # train = (claims, contexts, targets); ocnli = (premise, hypothesis, target)
if SMOKE:
    train, warm = tuple(c[:240] for c in train), tuple(c[:240] for c in warm)
short = REPO.split("/")[-1]
fp = hashlib.sha256(json.dumps([f"ovr67c{K}", REPO, revision, SEED, LR, EPOCHS, WARM_EPOCHS, BS, GA, MAXC, MAXQ, PREFIX, MIDDLE, SUFFIX,
                                train, warm, D["dev"], D["test"]], ensure_ascii=False).encode()).hexdigest()[:12]
cache = OUT / f"ovr67{'smoke' if SMOKE else ''}_c{K}_{fp}.pt"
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
model.cls_head = torch.nn.Linear(model.lm_head.in_features, 2, bias=False)
rows = model.lm_head.weight[[x[0] for x in letters]].detach()
with torch.no_grad():   # output 0 = rest (mean of the other two letters), output 1 = this class
    model.cls_head.weight.copy_(torch.stack([rows[[j for j in range(3) if j != K]].mean(0), rows[K]]))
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
    model.eval(); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); out = torch.empty(len(seqs), 2)
    for st in range(0, len(order), 16):
        b = order[st:st + 16]; out[b] = batch_logits([seqs[i] for i in b]).cpu()
    return out.softmax(1)

if K == 2:   # no-neutral OCNLI has no NEI-like pairs (all targets 0), so the NEI adapter skips the warm-up (fixed in advance)
    print("class 2 (NEI): OCNLI warm-up skipped", flush=True)
else:
    print(f"OCNLI warm-up: {len(E['warm'])} pairs, {WARM_EPOCHS} epoch", flush=True)
    train_run(E["warm"], list(warm[2]), WARM_EPOCHS, SEED)
    od = [int(t == K) for t in D["ocnli_dev"][2][:len(E["ocnli_dev"])]]
    print("OCNLI dev accuracy after warm-up: %.4f" % (predict(E["ocnli_dev"]).argmax(1) == torch.tensor(od)).float().mean().item(), flush=True)
print(f"CFEVER: {len(E['train'])} examples, {EPOCHS} epochs", flush=True)
train_run(E["train"], list(train[2]), EPOCHS, SEED)
probs = {"dev": predict(E["dev"]), "test": predict(E["test"])}
gold = torch.tensor(D["gold"][:len(E["dev"])])
print(f"class {K}-vs-rest dev accuracy: %.4f" % (probs["dev"].argmax(1) == (gold == K).long()).float().mean().item(), flush=True)
probs = {sp: v[:, 1].contiguous() for sp, v in probs.items()}
OUT.mkdir(parents=True, exist_ok=True); tmp = cache.with_suffix(".tmp"); torch.save(probs, tmp); os.replace(tmp, cache)
print("saved", cache, f"| total {(time.time() - t0) / 60:.1f} min")
