"""Diagnose completed sub 8 using gold dev labels and saved diagnostics."""
import collections,csv,json
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis/submission8_review';OUT.mkdir(exist_ok=True)
d=json.loads((ROOT/'bert_student_output/past_submissions/submission-8/submission-8-dev-diagnostics.json').read_text());g=json.loads((ROOT/'bert_student_output/past_submissions/submission-8/submission-8-gold-diagnostic.json').read_text())
rows=list(csv.DictReader((ROOT/'bert_student_output/past_submissions/submission-8/submission-8-dev-predictions.csv').open()));dev=[json.loads(l) for l in (ROOT/'dev.jsonl').open()];assert [int(r['id']) for r in rows]==[r['id'] for r in dev]
labels=['supports','refutes','NOT ENOUGH INFO'];y=np.array([labels.index(r['label']) for r in dev]);p8=np.array([labels.index(r['predicted_label']) for r in rows]);correct8=p8==y
caches8=[torch.load(ROOT/'bert_student_output'/f'cls_probs_{n}.pt',weights_only=True,map_location='cpu') for n in ['chinese-roberta-wwm-ext-large_9f0e310f9c22','chinese-macbert-large_240366c772b0']]
assert np.array_equal(torch.stack([c['dev'].float() for c in caches8]).mean(0).argmax(1).numpy(),p8)
sub=list(csv.DictReader((ROOT/'bert_student_output/past_submissions/submission-8/submission-8.csv').open()));tests=[json.loads(l) for l in (ROOT/'test.jsonl').open()];assert [int(r['id']) for r in sub]==[r['id'] for r in tests]
assert [labels[x] for x in torch.stack([c['test'].float() for c in caches8]).mean(0).argmax(1).tolist()]==[r['predicted_label'] for r in sub]
cm=np.zeros((3,3),int);np.add.at(cm,(y,p8),1)
mp=np.array([r['label']!='NOT ENOUGH INFO' and all(len({e[2] for e in group})>1 for group in r['evidence']) for r in dev]);coverage={r['id']:r for r in d['coverage_rows']}
records=[]
for i in np.flatnonzero(mp):
 c=coverage[dev[i]['id']];stage='gold_in_top5' if c['top5_sentences'] else 'reranking' if c['preselected_sentences'] else 'preselection' if c['candidate_pages'] else 'document_retrieval'
 records.append({'id':dev[i]['id'],'claim':dev[i]['claim'],'gold_label':dev[i]['label'],'predicted_label':labels[p8[i]],'correct':bool(correct8[i]),'earliest_loss':stage,**{k:c[k] for k in ['candidate_pages','preselected_sentences','top5_sentences']}})
comparisons={}
for version,names in [(6,['chinese-roberta-wwm-ext-large_89e6f4896b5c','chinese-macbert-large_69f01f97f5e8','Erlangshen-Roberta-330M-NLI_94f07bc6ff83']),(7,['chinese-roberta-wwm-ext-large_f0ab0dbb6f66','chinese-macbert-large_ea047e7f28e6','Erlangshen-Roberta-330M-NLI_6f5374892c8e'])]:
 old=torch.stack([torch.load(ROOT/'bert_student_output'/f'cls_probs_{n}.pt',weights_only=True,map_location='cpu')['dev'].float() for n in names]).mean(0).argmax(1).numpy();oc=old==y;delta=correct8.astype(float)-oc.astype(float);rng=np.random.default_rng(2026)
 boot=np.array([delta[rng.integers(0,len(y),len(y))].mean() for _ in range(3000)])
 comparisons[str(version)]={'label_changes':int((old!=p8).sum()),'fixed':int((~oc&correct8).sum()),'broken':int((oc&~correct8).sum()),'net_correct':int(correct8.sum()-oc.sum()),'multi_page_fixed':int((~oc&correct8&mp).sum()),'multi_page_broken':int((oc&~correct8&mp).sum()),'other_net_correct':int(correct8[~mp].sum()-oc[~mp].sum()),'paired_accuracy_delta_ci95':np.quantile(boot,[.025,.975]).tolist()}
summary={'submission':8,'overall':d['overall'],'confusion':cm.tolist(),'labels':labels,'multi_page_label_correct':int(correct8[mp].sum()),'multi_page_errors':int((~correct8[mp]).sum()),'multi_page_error_transitions':dict(collections.Counter(f"{r['gold_label']} -> {r['predicted_label']}" for r in records if not r['correct'])),'stage_counts':dict(collections.Counter(r['earliest_loss'] for r in records)),'stage_label_error_counts':dict(collections.Counter(r['earliest_loss'] for r in records if not r['correct'])),'comparisons':comparisons,'matched_control_exists':(ROOT/'bert_student_output/past_submissions/submission-8/submission-8-control-dev-diagnostics.json').exists(),'gold_diagnostic':g,'test_label_counts':dict(collections.Counter(r['predicted_label'] for r in sub)),'artifact_checks':'Dev and test IDs align; saved probability caches reproduce all 3000 dev and 6000 test labels.'}
summary.update(public_lb=0.88800, public_lb_reported_date='2026-11-08', public_lb_source='user-reported', public_lb_changes={'vs_sub4':-0.002,'vs_sub6':0.005,'vs_sub7':0.014})
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
with (OUT/'multi_page_cases.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
with (OUT/'all_dev_errors.csv').open('w') as f:
 fields=['id','claim','domain','gold_label','predicted_label','requires_multiple_pages'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for i,r in enumerate(dev):
  if not correct8[i]:w.writerow({'id':r['id'],'claim':r['claim'],'domain':r['domain'],'gold_label':r['label'],'predicted_label':labels[p8[i]],'requires_multiple_pages':bool(mp[i])})
print(json.dumps(summary,ensure_ascii=False,indent=2))
