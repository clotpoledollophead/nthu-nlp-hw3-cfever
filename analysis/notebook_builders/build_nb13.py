import nbformat as nbf
from pathlib import Path
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Submission 13 — Erlangshen-DeBERTa-v2-710M classifier (traditional→simplified input)

**One change vs submission 6:** add a new classifier, `IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese` (710M parameters).
Earlier it was rejected because 20.6% of its tokens were `[UNK]` on CFEVER text. That happens because it was pretrained on
simplified Chinese. Converting claims and evidence with OpenCC `t2s` reduces `[UNK]` to **0.2%** (RoBERTa-L: 0.42%).

Fixed from submission 6: the 33,255 classifier training examples (gold-first evidence plus synthetic NEI/refutes), dev/test top-5
evidence (reranker `a57270abb0a7`, verified to reproduce sub 6 exactly), 2 epochs, batch 4 × grad-accum 4, max length 512,
linear warmup 10%, weight decay 0.01, gradient clipping 1.0, seed 2026. Learning rate is 1e-5 (sub 6: 2e-5), because large DeBERTa
models often diverge at 2e-5.

The checkpoint is stored in float16. It must be loaded as float32, otherwise AdamW's epsilon underflows and the first update writes NaN.

Outputs: `submission-13-deberta.csv` (DeBERTa alone) and `submission-13-deberta-plus-sub6.csv` (equal average with the three sub-6
classifiers; no dev-tuned weights or offsets). Run from the project root with the **nlp-hw3** kernel; requires `pip install opencc`.
Saved weights and probabilities are reused when present."""),
code("""# Written with help from Claude (Anthropic), a generative AI assistant.
import os, json, re, math, random, time, glob
from pathlib import Path
import numpy as np, pandas as pd, torch, opencc
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
ROOT = Path.cwd(); assert (ROOT / 'dev.jsonl').is_file(), 'Run from the project root'
OUT = ROOT / 'bert_student_output'
MODEL = 'IDEA-CCNL/Erlangshen-DeBERTa-v2-710M-Chinese'
LR, EPOCHS, BATCH, ACCUM, MAXLEN, SEED = 1e-5, 2, 4, 512, 2026, 2026
TAG = f"{MODEL.split('/')[-1]}-t2s-lr{LR:g}"
MODEL_DIR = OUT / f'cls_model_sub13_{TAG}'
PROBS = OUT / f'cls_probs_sub13_{TAG}.pt'
LABELS = ['supports', 'refutes', 'NOT ENOUGH INFO']
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device('cuda')
cc = opencc.OpenCC('t2s')   # traditional -> simplified, so the DeBERTa vocabulary covers the text"""),
code("""# Written with help from Claude (Anthropic), a generative AI assistant.
# Training examples: the exact sub-6 classifier examples (gold-first evidence + synthetic augmentation), cached by the sub-6 recipe.
examples = json.loads((OUT / 'llm_finetuned_sub6/training-examples.json').read_text())
tr_claims = [cc.convert(e['claim']) for e in examples]
tr_ctx = [cc.convert(e['context']) for e in examples]
tr_y = [int(e['target']) for e in examples]
print('Training examples:', len(examples), 'class counts:', np.bincount(tr_y))

# Dev/test evidence: saved sub-6 top-5 coordinates (control run reproduced sub 6 exactly).
dev = pd.read_json(ROOT / 'dev.jsonl', lines=True)
test = pd.read_json(ROOT / 'test.jsonl', lines=True)
art = json.loads((OUT / 'past_submissions/submission-12/submission-12-qualified-titles-evidence.json').read_text())
assert dev['id'].tolist() == art['dev_ids'] and test['id'].tolist() == art['test_ids']
needed = {p for k in ('dev_evidence', 'test_evidence') for ev in art[k] for p, s in ev}
sentences = {}
with (ROOT / 'wiki_pages.jsonl').open() as f:
    for line in f:
        page = json.loads(line)
        if page['id'] in needed:
            sentences[page['id']] = {int(a[0]): a[1].strip() for raw in page['lines'].split('\\n')
                                     if len(a := raw.split('\\t')) >= 2 and a[0].isdigit() and a[1].strip()}
def base_title(p): return re.sub(r'_\\(.*\\)$', '', p).replace('_', ' ').replace(' ', '')
def build_context(ev):
    # Same context format as the sub-6 classifiers: "title：sentences" per page, sentences in page order.
    return ' '.join(base_title(p) + '：' + ' '.join(sentences[p][s] for s in sorted(s for q, s in ev if q == p))
                    for p in dict.fromkeys(p for p, s in ev))
splits = {'dev': ([cc.convert(c) for c in dev['claim']], [cc.convert(build_context(e)) for e in art['dev_evidence']]),
          'test': ([cc.convert(c) for c in test['claim']], [cc.convert(build_context(e)) for e in art['test_evidence']])}
gold = np.array([LABELS.index(x) for x in dev['label']])
covered = np.array([r.label == 'NOT ENOUGH INFO' or any({(x[2], x[3]) for x in g} <= set(map(tuple, e)) for g in r.evidence)
                    for r, e in zip(dev.itertuples(), art['dev_evidence'])])
tok = AutoTokenizer.from_pretrained(MODEL)
sample = [tr_claims[i] + tr_ctx[i] for i in range(0, len(tr_claims), 11)]
ids = [i for t in sample for i in tok(t, add_special_tokens=False)['input_ids']]
print(f'[UNK] rate after t2s: {np.mean(np.array(ids) == tok.unk_token_id):.4%}')"""),
code("""# Written with help from Claude (Anthropic), a generative AI assistant.
def predict(model, claims, ctxs, bs=32):
    model.eval(); out = torch.empty(len(claims), 3)
    order = sorted(range(len(claims)), key=lambda i: len(claims[i]) + len(ctxs[i]))
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(order), bs):
            ids = order[s:s + bs]
            b = tok([claims[i] for i in ids], [ctxs[i] for i in ids], truncation=True, padding=True,
                    max_length=MAXLEN, return_tensors='pt').to(device)
            out[ids] = model(**b).logits.float().softmax(1).cpu()
    model.train(); return out

def report(p, name):
    pred = p.argmax(1).numpy(); ok = pred == gold
    print(f'{name}: dev accuracy {ok.mean():.4f}  strict CFEVER {(ok & covered).mean():.4f}  recall S/R/N '
          + '/'.join(f'{ok[gold == i].mean():.3f}' for i in range(3)))

def train():
    # float32 master weights: the checkpoint is fp16, and AdamW on fp16 weights underflows eps -> NaN.
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, dtype=torch.float32, num_labels=3,
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    bpe = math.ceil(len(tr_y) / BATCH); total = EPOCHS * math.ceil(bpe / ACCUM)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    order = list(range(len(tr_y))); rng = random.Random(SEED); t0 = time.time()
    for epoch in range(EPOCHS):
        model.train(); rng.shuffle(order); loss_sum = 0.; opt.zero_grad()
        for step, st in enumerate(range(0, len(order), BATCH), start=1):
            ids = order[st:st + BATCH]
            b = tok([tr_claims[i] for i in ids], [tr_ctx[i] for i in ids], truncation=True, padding=True,
                    max_length=MAXLEN, return_tensors='pt').to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model(**b, labels=torch.tensor([tr_y[i] for i in ids], device=device)).loss
            assert torch.isfinite(loss), f'non-finite loss at step {step}'
            (loss / ACCUM).backward(); loss_sum += loss.item()
            if step % ACCUM == 0 or step == bpe:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(); sched.step()
            if step % 500 == 0:
                print(f'epoch {epoch+1} step {step}/{bpe} loss {loss_sum/step:.4f} {time.time()-t0:.0f}s')
        report(predict(model, *splits['dev']), f'epoch {epoch+1}')
    model.save_pretrained(MODEL_DIR); tok.save_pretrained(MODEL_DIR)
    return model

if PROBS.exists():
    probs = torch.load(PROBS, map_location='cpu', weights_only=True)
    assert probs['evidence_fingerprint'] == art['fingerprint']
    print('Loaded saved DeBERTa probabilities:', PROBS)
else:
    if (MODEL_DIR / 'config.json').exists():
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32).to(device)
        print('Loaded saved DeBERTa weights:', MODEL_DIR)
    else:
        model = train()
    probs = {'dev': predict(model, *splits['dev']), 'test': predict(model, *splits['test']),
             'model': MODEL, 'lr': LR, 't2s': True, 'evidence_fingerprint': art['fingerprint']}
    torch.save(probs, PROBS)
    del model; torch.cuda.empty_cache()
report(probs['dev'], 'DeBERTa-710M (t2s)')"""),
code("""# Written with help from Claude (Anthropic), a generative AI assistant.
# Sub-6 members (RoBERTa-L, MacBERT-L, Erlangshen-NLI) on the same evidence, from the verified sub-12 control caches.
sub6 = [torch.load(f, map_location='cpu', weights_only=True) for f in sorted(glob.glob(str(OUT / 'cls_probs_sub12_blend_sub6_*.pt')))]
assert len(sub6) == 3
arms = {
    'sub6-reference': {s: torch.stack([m[s] for m in sub6]).mean(0) for s in ('dev', 'test')},
    'deberta': {s: probs[s] for s in ('dev', 'test')},
    'deberta-plus-sub6': {s: torch.stack([probs[s]] + [m[s] for m in sub6]).mean(0) for s in ('dev', 'test')},
}
sample_sub = pd.read_csv(ROOT / 'sample_submission.csv')
assert sample_sub['id'].tolist() == test['id'].tolist()
results = {}
for name, p in arms.items():
    report(p['dev'], name)
    pred = p['dev'].argmax(1).numpy(); ok = pred == gold
    results[name] = {'dev_accuracy': float(ok.mean()), 'dev_strict_cfever': float((ok & covered).mean())}
    if name == 'sub6-reference': continue
    labels = [LABELS[i] for i in p['test'].argmax(1).tolist()]
    sub = pd.DataFrame({'id': test['id'], 'predicted_label': labels,
                        'predicted_evidence': [json.dumps([] if l == 'NOT ENOUGH INFO' else ev, ensure_ascii=False)
                                               for l, ev in zip(labels, art['test_evidence'])]})
    assert list(sub.columns) == list(sample_sub.columns) and sub['id'].is_unique and len(sub) == len(test)
    path = OUT / f'submission-13-{name}.csv'; sub.to_csv(path, index=False)
    results[name]['test_label_counts'] = sub['predicted_label'].value_counts().to_dict()
    print('  wrote', path, results[name]['test_label_counts'])
(OUT / 'submission-13-dev-diagnostics.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'nlp-hw3 (3.11.15)', 'language': 'python', 'name': 'python3'},
                                                'language_info': {'name': 'python', 'version': '3.11.15'}})
out = Path('/workspace/S115065538/nthu-nlp-hw3-cfever/NLP_HW3_NTHU_115065538_submission13.ipynb')
assert not out.exists()
nbf.write(nb, out); print('wrote', out)
