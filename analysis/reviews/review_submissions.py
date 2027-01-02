"""Review saved predictions without retraining or changing submission files."""
import csv,itertools,json,re
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
LABELS=['supports','refutes','NOT ENOUGH INFO']
dev=[json.loads(l) for l in (ROOT/'dev.jsonl').open()]
y=np.array([LABELS.index(r['label']) for r in dev])
names=['chinese-roberta-wwm-ext-large_89e6f4896b5c','chinese-macbert-large_69f01f97f5e8','Erlangshen-Roberta-330M-NLI_94f07bc6ff83']
caches=[torch.load(ROOT/'bert_student_output'/f'cls_probs_{n}.pt',weights_only=True,map_location='cpu') for n in names]
p=np.stack([c['dev'].float().numpy() for c in caches]); ensemble=p.mean(0); pred=ensemble.argmax(1)
report={'labels':LABELS,'dev':{}}
for label,probs in [('roberta',p[0]),('macbert',p[1]),('erlangshen',p[2]),('two_model',p[:2].mean(0)),('three_model',ensemble)]:
 pr=probs.argmax(1);cm=np.zeros((3,3),dtype=int)
 np.add.at(cm,(y,pr),1)
 report['dev'][label]={'accuracy':float((pr==y).mean()),'confusion':cm.tolist()}
report['slices']={}
slices={}
for d in sorted({r.get('domain','unknown') for r in dev}):slices['domain:'+d]=np.array([r.get('domain')==d for r in dev])
for title,fn in [('arabic_digits',lambda r:bool(re.search(r'\d',r['claim']))),('no_arabic_digits',lambda r:not re.search(r'\d',r['claim'])),('single_sentence_gold',lambda r:r['label']!='NOT ENOUGH INFO' and min(len({(e[2],e[3]) for e in g}) for g in r['evidence'])==1),('multi_sentence_gold',lambda r:r['label']!='NOT ENOUGH INFO' and min(len({(e[2],e[3]) for e in g}) for g in r['evidence'])>1)]:slices[title]=np.array([fn(r) for r in dev],dtype=bool)
for title,m in slices.items():
 report['slices'][title]={'n':int(m.sum()),'accuracy':float((pred[m]==y[m]).mean()),'per_class_recall':{l:float((pred[m&(y==i)]==i).mean()) if (m&(y==i)).any() else None for i,l in enumerate(LABELS)}}
a=p[:2].mean(0).argmax(1);b=p[2].argmax(1)
report['ensemble_diagnostics']={'erlangshen_fixes_two_model':int(((a!=y)&(b==y)).sum()),'erlangshen_breaks_two_model':int(((a==y)&(b!=y)).sum()),'any_member_correct':float((p.argmax(2)==y).any(0).mean())}
# Paired bootstrap: three-model minus Erlangshen, same examples.
rng=np.random.default_rng(115065538);delta=(pred==y).astype(float)-(b==y).astype(float)
boot=np.array([delta[rng.integers(0,len(y),len(y))].mean() for _ in range(3000)])
report['ensemble_diagnostics']['three_minus_erlangshen_accuracy_ci95']=np.quantile(boot,[.025,.975]).tolist()
# Cross-fit a coarse simplex of ensemble weights; no offsets, no retraining.
weights=np.array([(i/4,j/4,(4-i-j)/4) for i in range(5) for j in range(5-i)])
fold=np.empty(len(y),int)
for c in range(3):
 ix=np.flatnonzero(y==c);rng.shuffle(ix);fold[ix]=np.arange(len(ix))%5
cross=np.empty_like(y);chosen=[]
for f in range(5):
 tr=fold!=f;te=~tr
 acc=[(np.einsum('m,mnc->nc',w,p[:,tr]).argmax(1)==y[tr]).mean() for w in weights]
 w=weights[np.argmax(acc)];chosen.append(w.tolist());cross[te]=np.einsum('m,mnc->nc',w,p[:,te]).argmax(1)
report['crossfit_weights']={'accuracy':float((cross==y).mean()),'weights_by_fold_roberta_macbert_erlangshen':chosen,'note':'Exploratory: dev has already been used for earlier model choices.'}
subs={}
expected=[str(json.loads(l)['id']) for l in (ROOT/'test.jsonl').open()]
for i in range(1,7):
 rows=list(csv.DictReader((ROOT/'bert_student_output/past_submissions'/f'submission-{i}.csv').open()))
 ids=[r['id'] for r in rows]; labs=[r['predicted_label'] for r in rows]; ev=[json.loads(r['predicted_evidence']) for r in rows]
 subs[i]=(labs,ev)
 report.setdefault('submissions',{})[i]={'n':len(rows),'ids_match_test_order':ids==expected,'unique_ids':len(set(ids)),'label_counts':{l:labs.count(l) for l in LABELS},'evidence_lengths':{str(n):sum(len(e)==n for e in ev) for n in sorted(set(map(len,ev)))},'verifiable_missing_evidence':sum(l!='NOT ENOUGH INFO' and not e for l,e in zip(labs,ev))}
report['comparisons']={}
for a,b in itertools.combinations(subs,2):
 la,ea=subs[a];lb,eb=subs[b];valid=[i for i in range(len(la)) if la[i]!='NOT ENOUGH INFO' and lb[i]!='NOT ENOUGH INFO']
 report['comparisons'][f'{a}_vs_{b}']={'label_changes':sum(x!=z for x,z in zip(la,lb)),'transitions':{f'{x} -> {z}':sum(u==x and v==z for u,v in zip(la,lb)) for x in LABELS for z in LABELS if x!=z},'mean_shared_evidence_both_verifiable':float(np.mean([len(set(map(tuple,ea[i]))&set(map(tuple,eb[i]))) for i in valid]))}
# Verify saved sub-6 labels correspond exactly to latest cached probabilities.
report['sub6_cache_label_mismatches']=sum(LABELS[i]!=l for i,l in zip(torch.stack([c['test'].float() for c in caches]).mean(0).argmax(1).tolist(),subs[6][0]))
# Export the exact current dev failures for targeted manual review.
with (ROOT/'analysis/reviews/submission6_dev_errors.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=['id','domain','claim','gold_label','predicted_label','confidence','minimum_gold_sentences','gold_evidence'])
 writer.writeheader()
 for i,r in enumerate(dev):
  if pred[i]==y[i]: continue
  writer.writerow({'id':r['id'],'domain':r.get('domain',''),'claim':r['claim'],'gold_label':r['label'],'predicted_label':LABELS[pred[i]],'confidence':float(ensemble[i].max()),'minimum_gold_sentences':min((len({(e[2],e[3]) for e in g}) for g in r['evidence']),default=0) if r['label']!='NOT ENOUGH INFO' else 0,'gold_evidence':json.dumps(r['evidence'],ensure_ascii=False)})
(ROOT/'analysis/reviews/submission_review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
