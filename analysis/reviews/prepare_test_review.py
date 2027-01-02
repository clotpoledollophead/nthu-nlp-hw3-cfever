"""Build review dossiers from archived submissions and supplied wiki, without test labels."""
import collections,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/test_prediction_review';OUT.mkdir(exist_ok=True)
claims=[json.loads(l) for l in (ROOT/'test.jsonl').open()];subs={}
for i in range(1,7):
 rows=list(csv.DictReader((ROOT/f'bert_student_output/past_submissions/submission-{i}.csv').open()))
 subs[i]={int(r['id']):{'label':r['predicted_label'],'evidence':json.loads(r['predicted_evidence'])} for r in rows}
needed={p for s in subs.values() for r in s.values() for p,_ in r['evidence']};pages={}
for l in (ROOT/'wiki_pages.jsonl').open():
 p=json.loads(l)
 if p['id'] in needed:
  sentences={}
  for raw in p['lines'].split('\n'):
   parts=raw.split('\t')
   if len(parts)>=2 and parts[0].isdigit() and parts[1].strip():sentences[int(parts[0])]=parts[1].strip()
  pages[p['id']]=sentences
records=[]
for row in claims:
 id=row['id'];labs=[subs[i][id]['label'] for i in range(1,7)];evidence=list(dict.fromkeys((p,s) for i in [6,5,4,3,2,1] for p,s in subs[i][id]['evidence']))
 records.append({'id':id,'claim':row['claim'],'labels':labs,'sub4_vs_sub6':labs[3]!=labs[5],'num_distinct_labels':len(set(labs)),'evidence':[{'page':p,'sid':s,'text':pages.get(p,{}).get(s,'MISSING')} for p,s in evidence]})
(OUT/'dossiers.json').write_text(json.dumps(records,ensure_ascii=False))
(OUT/'cited_wiki_pages.json').write_text(json.dumps(pages,ensure_ascii=False))
print('Claims',len(records),'any label disagreement',sum(r['num_distinct_labels']>1 for r in records),'4 vs 6',sum(r['sub4_vs_sub6'] for r in records),'cited pages',len(pages))
# Start with cases where the two strongest leaderboard submissions disagree.
review=[r for r in records if r['sub4_vs_sub6']]
with (OUT/'disagreements.txt').open('w') as f:
 for r in review:
  f.write(f"\nID {r['id']} | labels 1..6: {r['labels']}\nCLAIM: {r['claim']}\n")
  for e in r['evidence'][:8]:f.write(f"{e['page']} [{e['sid']}]: {e['text']}\n")
