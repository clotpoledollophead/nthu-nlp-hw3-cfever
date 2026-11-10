"""Reconstruct sub6 TRAIN retrieval and execute its original classifier-example recipe."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import ast,json,math,random,re,collections,hashlib,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT=ROOT/'bert_student_output/llm_finetuned_sub6'
OUT.mkdir(exist_ok=True)
SEED=2026
random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
device=torch.device('cuda');USE_AMP=True;AMP_DTYPE=torch.bfloat16
WIKI_PATH=ROOT/'wiki_pages.jsonl'
CANDIDATE_PAGES=30;DENSE_PAGES=20;SENT_PRESELECT=100;EVIDENCE_TOP_K=5
RERANK_MAX_LENGTH=128;RERANK_BATCH_SIZE=16;BALANCE_CLASSES=True
PINNED_DENSE_DIR=ROOT/'bert_student_output/dense_finetuned'
PINNED_RERANK_DIR=ROOT/'bert_student_output/rerank_round1_chinese-roberta-wwm-ext-large_a57270abb0a7'
source=ROOT/'past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission6.ipynb'
nb=json.loads(source.read_text())
def cell(i):return ''.join(nb['cells'][i]['source'])
def definitions(i):
    tree=ast.parse(cell(i));tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    exec(compile(tree,str(source),'exec'),globals())
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,default=str).encode()).hexdigest()
identity={'recipe':cell(30),'wiki_size':WIKI_PATH.stat().st_size,'train_sha':hashlib.sha256((ROOT/'train.jsonl').read_bytes()).hexdigest(),
          'reranker':str(PINNED_RERANK_DIR),'dense':str(PINNED_DENSE_DIR),'dense_pages':DENSE_PAGES,'preselect':SENT_PRESELECT,'version':1}
key=digest(identity)[:16]
manifest=OUT/'training-manifest.json'
if manifest.exists() and (OUT/'training-examples.json').exists():
    m=json.loads(manifest.read_text())
    if m['key']==key:
        print('Reuse completed training dataset',m['n'],flush=True);raise SystemExit(0)
train_df=pd.read_json(ROOT/'train.jsonl',lines=True).reset_index(drop=True)
# Original title corpus/index and title matching functions.
exec(cell(7),globals())
MAX_TITLE_LENGTH=40
definitions(9);definitions(11)
train_title_documents=[retrieve_documents(c,CANDIDATE_PAGES) for c in train_df['claim']]
# Frozen inference helpers from the already verified sub12 control.
frozen=json.loads((ROOT/'past_notebooks/submission10-12/NLP_HW3_NTHU_115065538_submission12.ipynb').read_text())
exec(''.join(frozen['cells'][15]['source']),globals())
cache=OUT/f'train-documents-{key}.json'
if cache.exists():train_documents=json.loads(cache.read_text())
else:
    dense_model=AutoModel.from_pretrained(PINNED_DENSE_DIR,dtype=ENCODE_DTYPE,local_files_only=True).to(device).eval()
    vectors=torch.load(ROOT/'bert_student_output/page_embeddings_bge_m3_finetuned.pt',map_location='cpu',weights_only=True)
    assert len(vectors)==len(lead_ids)
    page_vectors=to_device_vectors(vectors)
    dense=dense_search(dense_model,page_vectors,train_df['claim'],DENSE_PAGES)
    train_documents=[list(dict.fromkeys(a+b)) for a,b in zip(train_title_documents,dense)]
    cache.write_text(json.dumps(train_documents,ensure_ascii=False))
    del dense_model,page_vectors,vectors;gc.collect();torch.cuda.empty_cache()
needed_pages={p for docs in train_documents for p in docs}
needed_pages.update(e[2] for row in train_df.itertuples() if row.label.upper()!='NOT ENOUGH INFO' for g in row.evidence for e in g)
page_sentences={}
definitions(21);load_page_sentences(needed_pages)
# Same lexical preselection, positive-minus-negative reranker score, stable sorting.
rerank_defs=ast.parse(''.join(frozen['cells'][22]['source']))
rerank_defs.body=[x for x in rerank_defs.body if isinstance(x,ast.FunctionDef)]
exec(compile(rerank_defs,'frozen-reranker','exec'),globals())
tokenizer=AutoTokenizer.from_pretrained(PINNED_RERANK_DIR,local_files_only=True)
rerank_model=AutoModelForSequenceClassification.from_pretrained(PINNED_RERANK_DIR,local_files_only=True).to(device).eval()
train_ranked=[]
shards=OUT/f'train-rank-shards-{key}';shards.mkdir(exist_ok=True)
for start in range(0,len(train_df),128):
    path=shards/f'{start:06d}.json'
    if path.exists():ranked=json.loads(path.read_text())
    else:
        claims=train_df['claim'].iloc[start:start+128].tolist()
        cands=[preselect_sentences(c,docs,SENT_PRESELECT) for c,docs in zip(claims,train_documents[start:start+128])]
        ranked=to_ranked(rerank_scored(claims,cands))
        path.write_text(json.dumps(ranked,ensure_ascii=False))
    train_ranked.extend(ranked)
    if start%512==0:print('TRAIN reranked',len(train_ranked),'/',len(train_df),flush=True)
assert len(train_ranked)==len(train_df)
del rerank_model;gc.collect();torch.cuda.empty_cache()
definitions(26)
# Execute the original annotation-backed gold-first construction and augmentation unmodified.
exec(cell(30),globals())
examples=[{'claim':c,'context':e,'target':int(y)} for c,e,y in zip(cls_claims,cls_contexts,cls_targets)]
assert len(examples)>0
counts=collections.Counter(x['target'] for x in examples)
assert len(set(counts.values()))==1,counts
(OUT/'training-examples.json').write_text(json.dumps(examples,ensure_ascii=False))
manifest.write_text(json.dumps({'key':key,'n':len(examples),'class_counts':dict(counts),'examples_sha':digest(examples),'identity':identity},ensure_ascii=False,indent=2))
print('Prepared',len(examples),'balanced TRAIN examples',dict(counts),flush=True)
