import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
TOK = AutoTokenizer.from_pretrained("bert-base-chinese")
WS = AutoModelForTokenClassification.from_pretrained("ckiplab/bert-base-chinese-ws").eval()
POS = AutoModelForTokenClassification.from_pretrained("ckiplab/bert-base-chinese-pos").eval()
def _char_labels(model, texts):
    chars = [list(t[:500]) for t in texts]
    enc = TOK(chars, is_split_into_words=True, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        ids = model(**enc).logits.argmax(-1)
    out = []
    for b, cs in enumerate(chars):
        wid = enc.word_ids(b); lab = {}
        for k, w in enumerate(wid):
            if w is not None and w not in lab:
                lab[w] = model.config.id2label[int(ids[b, k])]
        out.append([lab.get(i, "B") for i in range(len(cs))])
    return chars, out
def tag(texts):
    chars, ws = _char_labels(WS, texts)
    _, pos = _char_labels(POS, texts)
    res = []
    for cs, w, p in zip(chars, ws, pos):
        words = []
        for i, (c, l) in enumerate(zip(cs, w)):
            if l == "B" or not words:
                words.append([c, p[i]])
            else:
                words[-1][0] += c
        res.append([(a, b) for a, b in words])
    return res
