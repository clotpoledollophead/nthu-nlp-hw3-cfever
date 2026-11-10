"""Point notebooks at the organised bert_student_output/ layout (2026-11-10).

bert_student_output/
  models/retriever/      dense_finetuned/, page_embeddings_bge_m3_finetuned.pt
  models/rerankers/      rerank_round1_*
  models/classifiers/    cls_model_*
  cache/rerank_scores/   rerank_scores_*.json
  cache/cls_probs/       cls_probs_*.pt
  past_submissions/      submitted CSVs, evidence, diagnostics
  (new submission CSVs / evidence / diagnostics are still written at the top level)

Cache keys that hashed a model path keep hashing the old top-level path, so caches made before
the move still match. Only code cells change; outputs are kept.

Usage: python relayout_outputs.py NOTEBOOK.ipynb [...]
"""
import json, sys

DIRS = '''MODEL_DIR = OUTPUT_DIR / "models"    # retriever/, rerankers/, classifiers/
CACHE_DIR = OUTPUT_DIR / "cache"     # rerank_scores/, cls_probs/
RETRIEVER_DIR, RERANKER_DIR, CLASSIFIER_DIR = MODEL_DIR / "retriever", MODEL_DIR / "rerankers", MODEL_DIR / "classifiers"
SCORES_DIR, PROBS_DIR = CACHE_DIR / "rerank_scores", CACHE_DIR / "cls_probs"
for _d in (RETRIEVER_DIR, RERANKER_DIR, CLASSIFIER_DIR, SCORES_DIR, PROBS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
'''
REPLACEMENTS = [
    ('OUTPUT_DIR / "dense_finetuned"', 'RETRIEVER_DIR / "dense_finetuned"'),
    ('OUTPUT_DIR / "page_embeddings_bge_m3_finetuned.pt"', 'RETRIEVER_DIR / "page_embeddings_bge_m3_finetuned.pt"'),
    ('OUTPUT_DIR / "rerank_round1_', 'RERANKER_DIR / "rerank_round1_'),
    ('OUTPUT_DIR / f"rerank_scores_', 'SCORES_DIR / f"rerank_scores_'),
    ('OUTPUT_DIR / f"cls_model_', 'CLASSIFIER_DIR / f"cls_model_'),
    ('OUTPUT_DIR / f"cls_probs_', 'PROBS_DIR / f"cls_probs_'),
    ('OUTPUT_DIR / model_dir', 'CLASSIFIER_DIR / model_dir'),
    ('OUTPUT_DIR / probs_file', 'PROBS_DIR / probs_file'),
    ('OUTPUT_DIR / f, map_location', 'PROBS_DIR / f, map_location'),
    # cache keys: keep the pre-move path so existing caches stay valid
    ('str(Path(model_dir).resolve())', 'str(OUTPUT_DIR.resolve() / Path(model_dir).name)'),
    ('fingerprint(str(model_dir), inference_fingerprint)', 'fingerprint(str(OUTPUT_DIR / model_dir.name), inference_fingerprint)'),
]
LEFTOVERS = ['OUTPUT_DIR / "dense', 'OUTPUT_DIR / "page_emb', 'OUTPUT_DIR / "rerank', 'OUTPUT_DIR / f"rerank',
             'OUTPUT_DIR / f"cls_', 'OUTPUT_DIR / model_dir', 'OUTPUT_DIR / probs_file', 'OUTPUT_DIR / f,',
             'Path(model_dir).resolve()']

for path in sys.argv[1:]:
    nb = json.load(open(path, encoding='utf-8'))
    done = 0
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        src = ''.join(cell['source'])
        if 'MODEL_DIR = OUTPUT_DIR / "models"' in src:
            raise SystemExit(f'{path}: already converted')
        new = src
        if 'PINNED_DENSE_DIR = OUTPUT_DIR' in new:
            new = new.replace('PINNED_DENSE_DIR = OUTPUT_DIR', DIRS + 'PINNED_DENSE_DIR = OUTPUT_DIR', 1)
        for old, rep in REPLACEMENTS:
            done += new.count(old)
            new = new.replace(old, rep)
        check = new.replace('OUTPUT_DIR / model_dir.name', '')   # the intended cache-key form
        left = [l for l in LEFTOVERS if l in check]
        assert not left, (path, left)
        if new != src:
            cell['source'] = new.splitlines(keepends=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write('\n')
    print(f'{path}: {done} replacements')
