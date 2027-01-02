"""Inference-only evidence intervention on 50 archived refutes-to-NEI errors."""
import ast,collections,csv,gc,json,math,random,re
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'analysis/refutes_diagnostic';OUT.mkdir(exist_ok=True)
nb=json.loads((ROOT/'past_notebooks/submission04-09/NLP_HW3_NTHU_115065538_submission6.ipynb').read_text())
# Reuse only function definitions from notebook; never execute training cells.
WIKI_PATH=ROOT/'wiki_pages.jsonl';device=torch.device('cuda');USE_AMP=True;AMP_DTYPE=torch.bfloat16
RERANK_BATCH_SIZE=16;RERANK_MAX_LENGTH=128;MAX_TITLE_LENGTH=40
for i in [7,9,11,15,21,22,26]:
 tree=ast.parse(''.join(nb['cells'][i]['source']))
 funcs=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
 exec(compile(ast.Module(body=funcs,type_ignores=[]),f'notebook_cell_{i}','exec'),globals())
dev=[json.loads(l) for l in (ROOT/'dev.jsonl').open()]
cache=torch.load(ROOT/'bert_student_output/cls_probs_Erlangshen-Roberta-330M-NLI_94f07bc6ff83.pt',weights_only=True,map_location='cpu')['dev'].float()
errors=list(csv.DictReader((ROOT/'analysis/reviews/submission6_dev_errors.csv').open()))
pool=[r for r in errors if r['gold_label']=='refutes' and r['predicted_label']=='NOT ENOUGH INFO']
# Deterministic random sampling inside priority strata, not highest-confidence sampling.
rng=random.Random(2026);multi=[r for r in pool if int(r['minimum_gold_sentences'])>1];single=[r for r in pool if int(r['minimum_gold_sentences'])==1]
rng.shuffle(multi);rng.shuffle(single);chosen=(multi+single)[:50]
byid={r['id']:i for i,r in enumerate(dev)};indices=[byid[int(r['id'])] for r in chosen];rows=[dev[i] for i in indices];claims=[r['claim'] for r in rows]
print('Selection:',len(rows),'multi-sentence:',sum(int(r['minimum_gold_sentences'])>1 for r in chosen),flush=True)
retrieval_file=OUT/'reconstructed_retrieval.json'
if retrieval_file.exists():
 retrieval=json.loads(retrieval_file.read_text());assert retrieval['ids']==[r['id'] for r in rows]
 documents=retrieval['documents'];candidates=retrieval['candidates'];ranked=retrieval['ranked']
else:
 print('Indexing wiki titles in original embedding order',flush=True)
 title_index=collections.defaultdict(list);lead_ids=[]
 with WIKI_PATH.open() as f:
  for l in f:
   r=json.loads(l);lead_ids.append(r['id']);title=base_title(r['id'])
   if len(title)>=2:title_index[title].append(r['id'])
 titles=[retrieve_documents(c,30) for c in claims]
 dense_dir=ROOT/'bert_student_output/dense_finetuned'
 dense_tokenizer=AutoTokenizer.from_pretrained(dense_dir,local_files_only=True)
 model=AutoModel.from_pretrained(dense_dir,local_files_only=True,dtype=torch.float16).to(device).eval()
 print('Loading saved page embeddings; no encoding or training',flush=True)
 vectors=torch.load(ROOT/'bert_student_output/page_embeddings_bge_m3_finetuned.pt',weights_only=True,map_location='cpu').to(device)
 assert len(vectors)==len(lead_ids)
 dense=dense_search(model,vectors,claims,20)
 documents=[list(dict.fromkeys(a+b)) for a,b in zip(titles,dense)]
 del model,vectors,dense_tokenizer,title_index,lead_ids;gc.collect();torch.cuda.empty_cache()
 page_sentences={};needed={p for ds in documents for p in ds};load_page_sentences(needed)
 candidates=[preselect_sentences(c,ds,100) for c,ds in zip(claims,documents)]
 rerank_dir=ROOT/'bert_student_output/rerank_round1_chinese-roberta-wwm-ext-large_a57270abb0a7'
 tokenizer=AutoTokenizer.from_pretrained(rerank_dir,local_files_only=True)
 rerank_model=AutoModelForSequenceClassification.from_pretrained(rerank_dir,local_files_only=True).to(device).eval()
 print('Reranking selected candidates',flush=True)
 ranked=to_ranked(rerank_scored(claims,candidates))
 retrieval={'ids':[r['id'] for r in rows],'documents':documents,'candidates':candidates,'ranked':ranked}
 retrieval_file.write_text(json.dumps(retrieval,ensure_ascii=False))
 del rerank_model,tokenizer;gc.collect();torch.cuda.empty_cache()
# Gold pages are loaded AFTER retrieval, without altering retrieved candidates.
page_sentences={};needed={p for rs in ranked for p,_ in rs}|{e[2] for r in rows for g in r['evidence'] for e in g};load_page_sentences(needed)
retrieved=[r[:5] for r in ranked];assisted=[];goldonly=[]
for row,rank in zip(rows,ranked):
 groups=[list(dict.fromkeys((e[2],e[3]) for e in g)) for g in row['evidence'] if all(e[3] in page_sentences.get(e[2],{}) for e in g)]
 assert groups,'Unreadable gold evidence'
 group=min(groups,key=len);assert len(group)<=5
 rankof={tuple(e):i for i,e in enumerate(rank)};gold=[list(e) for e in sorted(group,key=lambda e:rankof.get(e,len(rank)))]
 goldonly.append(gold);assisted.append(gold+[e for e in rank if e not in gold][:5-len(gold)])
model_dir=ROOT/'bert_student_output/cls_model_Erlangshen-Roberta-330M-NLI_5302a67f6d90'
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True);model=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True).to(device).eval()
print('Saved label order:',model.config.id2label,flush=True)
labels=['supports','refutes','NOT ENOUGH INFO']
contexts={k:[build_context(e) for e in ev] for k,ev in [('retrieved',retrieved),('gold_assisted',assisted),('gold_only',goldonly)]}
probs={k:pair_logits(model,tok,ctx,claims,512,8).float().softmax(1).numpy() for k,ctx in contexts.items()}
def contains_group(row,coords):
 return any({(e[2],e[3]) for e in g}<=set(map(tuple,coords)) for g in row['evidence'])
def visibility(evidence,context,claim):
 encoded=tok(context,claim,truncation=True,max_length=512,return_offsets_mapping=True)
 offsets=[o for o,seq in zip(encoded['offset_mapping'],encoded.sequence_ids()) if seq==0 and o[1]>o[0]]
 cutoff=max((b for a,b in offsets),default=0)
 # Locate exact sentence spans using the identical page/sentence ordering as build_context.
 cursor=0;visible=[];spans=[]
 for page in dict.fromkeys(p for p,_ in evidence):
  prefix=base_title(page)+'：';cursor+=len(prefix)
  ids=sorted(s for p,s in evidence if p==page)
  for j,sid in enumerate(ids):
   text=page_sentences[page][sid];start=cursor;end=start+len(text)
   full=end<=cutoff
   if full:visible.append([page,sid])
   spans.append({'page':page,'sid':sid,'start':start,'end':end,'fully_visible':full})
   cursor=end+(j<len(ids)-1)
  cursor+=1
 raw=tok(context,claim,truncation=False)['input_ids']
 return {'untruncated_tokens':len(raw),'truncated':len(raw)>512,'context_visible_end_char':cutoff,'visible_evidence':visible,'sentence_spans':spans}
records=[]
for j,(idx,row) in enumerate(zip(indices,rows)):
 groups=[{e[2] for e in g} for g in row['evidence']]
 v=visibility(retrieved[j],contexts['retrieved'][j],row['claim'])
 found_doc=any(g<=set(documents[j]) for g in groups);found_candidate=contains_group(row,candidates[j]);found_top5=contains_group(row,retrieved[j]);found_visible=contains_group(row,v['visible_evidence'])
 stage='gold_fully_visible' if found_visible else 'truncation' if found_top5 else 'reranking' if found_candidate else 'preselection' if found_doc else 'document_retrieval'
 record={'id':row['id'],'claim':row['claim'],'domain':row['domain'],'gold_label':row['label'],'minimum_gold_sentences':int(chosen[j]['minimum_gold_sentences']),'historical_erlangshen_prediction':labels[int(cache[idx].argmax())],'historical_erlangshen_probs':cache[idx].tolist(),'gold_group_in_documents':found_doc,'gold_group_in_candidates':found_candidate,'gold_group_in_top5':found_top5,'gold_group_fully_visible':found_visible,'earliest_failure_stage':stage,'retrieved_evidence':retrieved[j],'gold_only_evidence':goldonly[j],'visibility':v}
 for arm in probs:
  record[arm+'_prediction']=labels[int(probs[arm][j].argmax())];record[arm+'_probs']=probs[arm][j].tolist();record[arm+'_context']=contexts[arm][j]
  arm_evidence={'retrieved':retrieved,'gold_assisted':assisted,'gold_only':goldonly}[arm][j]
  record[arm+'_visibility']=visibility(arm_evidence,contexts[arm][j],row['claim'])
  record[arm+'_gold_fully_visible']=contains_group(row,record[arm+'_visibility']['visible_evidence'])
 records.append(record)
summary={'n':len(records),'multi_sentence':sum(r['minimum_gold_sentences']>1 for r in records),'selection':'Seed 2026; sample archived three-model refutes→NEI errors, multi-sentence stratum first. Not representative of all dev claims.','correct_by_arm':{k:sum(r[k+'_prediction']=='refutes' for r in records) for k in probs},'prediction_counts':{k:dict(collections.Counter(r[k+'_prediction'] for r in records)) for k in probs},'earliest_failure_stage':dict(collections.Counter(r['earliest_failure_stage'] for r in records)),'gold_assisted_fixes_retrieved_wrong':sum(r['retrieved_prediction']!='refutes' and r['gold_assisted_prediction']=='refutes' for r in records),'gold_only_fixes_retrieved_wrong':sum(r['retrieved_prediction']!='refutes' and r['gold_only_prediction']=='refutes' for r in records),'retrieved_prediction_differs_from_archived_erlangshen':sum(r['retrieved_prediction']!=r['historical_erlangshen_prediction'] for r in records),'max_abs_probability_difference_from_archive':max(abs(r['retrieved_probs'][k]-r['historical_erlangshen_probs'][k]) for r in records for k in range(3)),'retrieved_truncated':sum(r['visibility']['truncated'] for r in records)}
summary['gold_visible_by_arm']={k:sum(r[k+'_gold_fully_visible'] for r in records) for k in probs}
summary['retrieved_wrong_despite_visible_gold']=sum(r['gold_group_fully_visible'] and r['retrieved_prediction']!='refutes' for r in records)
(OUT/'cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n');(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
with (OUT/'cases.csv').open('w') as f:
 keys=['id','claim','domain','minimum_gold_sentences','earliest_failure_stage','gold_group_in_documents','gold_group_in_candidates','gold_group_in_top5','gold_group_fully_visible','historical_erlangshen_prediction','retrieved_prediction','gold_assisted_prediction','gold_only_prediction']
 w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in records)
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
