# Written with help from Claude (Anthropic), a generative AI assistant.
"""54: group V = RWKV-7 World 0.4B (attention-free RNN) trained like group W. Fixed before results:
LoRA r16 / alpha 32 / dropout 0.05 on all linear layers + a trainable 3-way head initialised from the ' A' ' B' ' C' token rows;
1 epoch OCNLI warm-up (entailment / contradiction, as W), then 2 epochs on W's CFEVER data; lr 2e-4, linear schedule with 10% warm-up,
batch 4 x accumulation 4, grad clip 1.0, bf16 autocast, seed 2030. Prompt = the Qwen groups' question in RWKV's chat format.
Evidence cut at 512 tokens and the claim at 128. Right padding (RWKV is recurrent), read at each example's last real token.
Input: the pickle dumped from the 49 Kaggle notebook (W's training data, OCNLI, dev / test inputs).
Output: bert_student_output/cache/cls_probs/cls_probs_sub54V_rwkv7-world-0.4B_<fingerprint>.pt  ({"dev": [3000, 3], "test": [6000, 3]}).
Usage: python analysis/rwkv/train_rwkv54.py INPUTS.pkl      (SUB54_SMOKE=1 for a short smoke test)
SUB54_DATA=x: group VX = the same recipe on X / Y's training data (no synthetic NEI made from refutes claims), for the 27b side."""
import hashlib, json, math, os, pickle, random, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from rwkv_common import model_dir, WorldTokenizer, REPO, REVISION
from fla.models import RWKV7ForCausalLM
from peft import LoraConfig, get_peft_model
from transformers import get_linear_schedule_with_warmup

SMOKE = os.environ.get("SUB54_SMOKE") == "1"
DATA = os.environ.get("SUB54_DATA", "w")   # "w": W's data (group V); "x": X / Y's data (group VX)
GROUP = "V" if DATA == "w" else "VX"
SEED, LR, EPOCHS, WARM_EPOCHS, BS, GA, MAXC, MAXQ = 2030, 2e-4, 2, 1, 4, 4, 512, 128
PREFIX = "User: 請根據證據判斷敘述。\n證據："
MIDDLE = "\n敘述："
SUFFIX = "\n選項：A 證據支持敘述　B 證據反駁敘述　C 證據不足以判斷\n只回答一個字母。\n\nAssistant:"
OUT = Path("bert_student_output/cache/cls_probs")
D = pickle.load(open(sys.argv[1], "rb"))
dev_ = torch.device("cuda")
tok = WorldTokenizer(model_dir() / "rwkv_vocab_v20230424.txt")
P, M, Q = tok.encode(PREFIX), tok.encode(MIDDLE), tok.encode(SUFFIX)
enc = lambda claims, ctxs: [[0] + P + tok.encode(x)[:MAXC] + M + tok.encode(c)[:MAXQ] + Q for c, x in zip(claims, ctxs)]
train, warm = (D["train"] if DATA == "w" else D["train_x"]), D["ocnli_train"]          # train = (claims, contexts, targets); ocnli = (premise, hypothesis, target)
if SMOKE:
    train, warm = tuple(c[:240] for c in train), tuple(c[:240] for c in warm)
fp = hashlib.sha256(json.dumps([f"sub54{GROUP}", REPO, REVISION, SEED, LR, EPOCHS, WARM_EPOCHS, BS, GA, MAXC, MAXQ, PREFIX, MIDDLE, SUFFIX,
                                train, warm, D["dev"], D["test"]], ensure_ascii=False).encode()).hexdigest()[:12]
cache = OUT / f"cls_probs_sub54{'smoke' if SMOKE else ''}{GROUP}_rwkv7-world-0.4B_{fp}.pt"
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
model = RWKV7ForCausalLM.from_pretrained(model_dir(), dtype=torch.float32)
assert sum(p.numel() for p in model.parameters()) < 1_000_000_000
model.cls_head = torch.nn.Linear(model.lm_head.in_features, 3, bias=False)
with torch.no_grad():
    model.cls_head.weight.copy_(model.lm_head.weight[[300, 301, 302]])   # ' A' ' B' ' C'
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", bias="none",
                                         modules_to_save=["cls_head"], exclude_modules=["cls_head", "lm_head"]))
model.to(dev_)
base = model.base_model.model
print("trainable", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)

def batch_logits(seqs):
    lens = torch.tensor([len(s) for s in seqs], device=dev_)
    ids = torch.zeros((len(seqs), int(lens.max())), dtype=torch.long, device=dev_)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s, device=dev_)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = base.model(input_ids=ids).last_hidden_state
        return base.cls_head(h[torch.arange(len(seqs), device=dev_), lens - 1]).float()

def train_run(seqs, targets, epochs, seed):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    bpe = math.ceil(len(seqs) / BS); total = epochs * math.ceil(bpe / GA)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    order, rng = list(range(len(seqs))), random.Random(seed)
    for ep in range(epochs):
        model.train(); rng.shuffle(order); opt.zero_grad(); tot, t1 = 0.0, time.time()
        for step, st in enumerate(range(0, len(order), BS), start=1):
            ids = order[st:st + BS]
            loss = torch.nn.functional.cross_entropy(batch_logits([seqs[i] for i in ids]), torch.tensor([targets[i] for i in ids], device=dev_))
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
        ids = order[st:st + 16]; out[ids] = batch_logits([seqs[i] for i in ids]).cpu()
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
