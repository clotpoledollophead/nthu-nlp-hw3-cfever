"""Paired dev correctness and test prediction/evidence comparison; no test truth."""
import collections,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/sub12_vs_11b';OUT.mkdir(exist_ok=True)
def artifact(v,suffix):
 return next(p for p in [ROOT/'bert_student_output'/f'submission-{v}{suffix}',ROOT/'bert_student_output/past_submissions'/f'submission-{v}{suffix}'] if p.exists())
def readcsv(p):return list(csv.DictReader(p.open()))
dev=[json.loads(l) for l in (ROOT/'dev.jsonl').open()];test=[json.loads(l) for l in (ROOT/'test.jsonl').open()]
frames={v:readcsv(artifact(v,'-dev-predictions.csv')) for v in ['11b','12']};traces={v:json.loads(artifact(v,'-bridge-trace.json').read_text()) for v in ['11b','12']}
for frame in frames.values():assert [int(r['id']) for r in frame]==[r['id'] for r in dev]
def coords(r):return json.loads(r['predicted_evidence'])
def found(g,e):return g['label']=='NOT ENOUGH INFO' or any({(x[2],x[3]) for x in group}<=set(map(tuple,e)) for group in g['evidence'])
def subset_summary(rows):
 return {'n':len(rows),'labels_changed':sum(r['label_changed'] for r in rows),'evidence_order_changed':sum(r['evidence_order_changed'] for r in rows),'evidence_set_changed':sum(r['evidence_set_changed'] for r in rows),'label_fixed':sum(not r['label_correct_11b'] and r['label_correct_12'] for r in rows),'label_broken':sum(r['label_correct_11b'] and not r['label_correct_12'] for r in rows),'strict_fixed':sum(not r['strict_correct_11b'] and r['strict_correct_12'] for r in rows),'strict_broken':sum(r['strict_correct_11b'] and not r['strict_correct_12'] for r in rows)}
records=[]
for g,a,b in zip(dev,frames['11b'],frames['12']):
 ea,eb=coords(a),coords(b);ca=a['predicted_label']==g['label'];cb=b['predicted_label']==g['label'];fa,fb=found(g,ea),found(g,eb)
 records.append({'id':g['id'],'claim':g['claim'],'domain':g['domain'],'gold_label':g['label'],
 'label_11b':a['predicted_label'],'label_12':b['predicted_label'],'label_changed':a['predicted_label']!=b['predicted_label'],
 'label_correct_11b':ca,'label_correct_12':cb,'complete_gold_11b':fa,'complete_gold_12':fb,
 'strict_correct_11b':ca and fa,'strict_correct_12':cb and fb,'evidence_order_changed':ea!=eb,
 'evidence_set_changed':set(map(tuple,ea))!=set(map(tuple,eb)),'evidence_11b':ea,'evidence_12':eb,'gold_evidence':g['evidence']})
summary={'dev':subset_summary(records),'by_gold_class':{lab:subset_summary([r for r in records if r['gold_label']==lab]) for lab in ['supports','refutes','NOT ENOUGH INFO']},'label_transitions':dict(collections.Counter(r['label_11b']+' -> '+r['label_12'] for r in records if r['label_changed']))}
changed=[r for r in records if r['label_changed'] or r['strict_correct_11b']!=r['strict_correct_12']]
for name,rs in [('dev_all.csv',records),('dev_changed_decisions.csv',changed)]:
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader()
  for r in rs:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in r.items()})
# Compare bridge discovery separately from evidence-set policy.
for split in ['dev','test']:
 ta,tb=traces['11b'][split],traces['12'][split];assert [r['id'] for r in ta]==[r['id'] for r in tb]
 summary[split+'_trace']={'n':len(ta),'different_initial_top5':sum(a['old_top5']!=b['old_top5'] for a,b in zip(ta,tb)),
 'different_bridge_pages':sum(a['new_pages']!=b['new_pages'] for a,b in zip(ta,tb)),
 'different_entity_plans':sum(a['entities']!=b['entities'] for a,b in zip(ta,tb)),
 'different_final_top5':sum(a['new_top5']!=b['new_top5'] for a,b in zip(ta,tb))}
 for r in tb:
  old=set(map(tuple,r['old_top5']));new=set(map(tuple,r['new_top5']));assert len(new-old)<=1
  if r['old_top5']:assert tuple(r['old_top5'][0]) in new
  if len(old)==5:assert len(old&new)>=4
suba,subb=readcsv(artifact('11b','.csv')),readcsv(artifact('12','.csv'))
assert [int(r['id']) for r in suba]==[int(r['id']) for r in subb]==[r['id'] for r in test]
test_changes=[]
for g,a,b in zip(test,suba,subb):
 ea,eb=coords(a),coords(b)
 if a['predicted_label']!=b['predicted_label']:
  test_changes.append({'id':g['id'],'claim':g['claim'],'label_11b':a['predicted_label'],'label_12':b['predicted_label'],
   'evidence_11b':ea,'evidence_12':eb,'status':'test correctness unknown'})
summary['test']={'n':len(test),'label_changes':len(test_changes),'label_transitions':dict(collections.Counter(r['label_11b']+' -> '+r['label_12'] for r in test_changes)),
'evidence_csv_changes':sum(a['predicted_evidence']!=b['predicted_evidence'] for a,b in zip(suba,subb)),
'warning':'NEI CSV evidence is empty, so CSV evidence differences partly reflect label changes; use bridge trace to compare full retrieved top5.'}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');(OUT/'changed_dev_cases.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2)+'\n');(OUT/'changed_test_cases.json').write_text(json.dumps(test_changes,ensure_ascii=False,indent=2)+'\n')
# Load only source sentences required to reason about changed DEV decisions.
needed={p for r in changed for k in ['evidence_11b','evidence_12'] for p,s in r[k]};wiki={}
for line in (ROOT/'wiki_pages.jsonl').open():
 p=json.loads(line)
 if p['id'] not in needed:continue
 lines={}
 for raw in p['lines'].split('\n'):
  v=raw.split('\t')
  if len(v)>=2 and v[0].isdigit() and v[1].strip():lines[int(v[0])]=v[1].strip()
 wiki[p['id']]=lines
for r in changed:
 r['only_11b_text']=[{'page':p,'sid':s,'text':wiki.get(p,{}).get(s,'')} for p,s in r['evidence_11b'] if [p,s] not in r['evidence_12']]
 r['only_12_text']=[{'page':p,'sid':s,'text':wiki.get(p,{}).get(s,'')} for p,s in r['evidence_12'] if [p,s] not in r['evidence_11b']]
(OUT/'changed_dev_cases_with_text.json').write_text(json.dumps(changed,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
for r in changed:
 print('\nCASE',r['id'],r['gold_label'],r['label_11b'],'->',r['label_12'],'strict',r['strict_correct_11b'],'->',r['strict_correct_12'],r['claim'])
 for k in ['only_11b_text','only_12_text']:
  print(k,[(e['page'],e['sid'],e['text'][:190]) for e in r[k]])
