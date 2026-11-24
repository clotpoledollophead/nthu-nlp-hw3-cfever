# Written with help from Claude (Anthropic), a generative AI assistant.
import collections, csv, difflib, glob, hashlib, json, random, re
from pathlib import Path
import opencc
import torch

OUTPUT_DIR = Path("bert_student_output")
PROBS_DIR = OUTPUT_DIR / "cache/cls_probs"
labels = ["supports", "refutes", "NOT ENOUGH INFO"]
read_jsonl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
dev, test = read_jsonl("dev.jsonl"), read_jsonl("test.jsonl")
gold = torch.tensor([labels.index(r["label"]) if r["label"] in labels else labels.index(r["label"].lower()) for r in dev])
ev20c = json.loads((OUTPUT_DIR / "past_submissions/submission-20c/submission-20c-evidence.json").read_text(encoding="utf-8"))
assert ev20c["dev_ids"] == [r["id"] for r in dev] and ev20c["test_ids"] == [r["id"] for r in test]
EV = {"dev": [[tuple(e) for e in x] for x in ev20c["dev_evidence"]], "test": [[tuple(e) for e in x] for x in ev20c["test_evidence"]]}
found = torch.tensor([r["label"].upper() == "NOT ENOUGH INFO" or any({(a[2], a[3]) for a in g} <= set(EV["dev"][n][:5]) for g in r["evidence"])
                      for n, r in enumerate(dev)])
strict = lambda pred: int(((pred == gold) & found).sum())

GROUPS = {"a": "sub20fA", "L": "sub20llm", "M": "sub20dx20c", "H": "sub21c", "P": "sub22", "W": "sub24e", "X": "sub27bX", "Y": "sub27bY"}
def load(prefix):   # the [!n] below skips *.retrain.pt (hex fingerprints never end in n)
    files = sorted(f for f in glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_*[!n].pt")) if "smoke" not in f)
    if __import__("os").environ.get("RETRAIN") == "1" and prefix in ("sub20fA", "sub49n"):   # preview: retrained encoders
        files = sorted(glob.glob(str(PROBS_DIR / f"cls_probs_{prefix}_*.retrain.pt")))
    assert files, prefix
    return [torch.load(f, map_location="cpu", weights_only=True) for f in files]
members = {g: load(p) for g, p in GROUPS.items()}
print({g: len(v) for g, v in members.items()})
group_mean = lambda g, sp: torch.stack([x[sp].float() for x in members[g]]).mean(0)
flat_mean = lambda gs, sp: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
def rule_28o(sp):
    p24, p27b = flat_mean("aLMHPW", sp), flat_mean("aLMXY", sp)
    rows = (p24.argmax(1) == 2) & (p27b.argmax(1) != 2)
    p24[rows] = p27b[rows]
    return p24
assert __import__("os").environ.get("RETRAIN") == "1" or strict(rule_28o("dev").argmax(1)) == 2348, "無法重現 28o 的 2348"
pred29e = json.loads((OUTPUT_DIR / "data/dev_predictions_29e.json").read_text(encoding="utf-8"))["pred"]
base29e = torch.tensor([labels.index(p) for p in pred29e])
assert strict(base29e) == 2350, "無法重現 29e 的 2350"
sub29e = list(csv.DictReader((OUTPUT_DIR / "past_submissions/submission-29e/submission-29e.csv").open(encoding="utf-8")))
assert [int(r["id"]) for r in sub29e] == [r["id"] for r in test]
test29e = [r["predicted_label"] for r in sub29e]
print("固定平均：24e", strict(flat_mean("aLMHPW", "dev").argmax(1)), "｜27b", strict(flat_mean("aLMXY", "dev").argmax(1)),
      "｜28o 2348 ｜29e 2350")
