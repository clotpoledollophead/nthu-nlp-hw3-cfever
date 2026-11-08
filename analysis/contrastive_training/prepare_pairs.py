"""Prepare annotation-backed train-only contrastive pairs; no inferred test labels."""
import collections,csv,difflib,json,random,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/contrastive_training'
rows=[json.loads(l) for l in (ROOT/'train.jsonl').open()]
def norm(x):return re.sub(r'\s+','',x)
def grams(x):x=norm(x);return {x[i:i+2] for i in range(len(x)-1)}
groups=collections.defaultdict(lambda:collections.defaultdict(list))
for i,r in enumerate(rows):
 if r['label'] not in ['supports','refutes']:continue
 for group in r['evidence']:
  coords=tuple(sorted({(e[2],e[3]) for e in group}))
  if coords and len(coords)<=5:groups[coords][r['label']].append(i)
raw=[];seen=set()
for coords,bylabel in sorted(groups.items()):
 if not bylabel['supports'] or not bylabel['refutes']:continue
 candidates=[]
 for a in bylabel['supports']:
  ga=grams(rows[a]['claim'])
  for b in bylabel['refutes']:
   if norm(rows[a]['claim'])==norm(rows[b]['claim']):continue
   gb=grams(rows[b]['claim']);sim=len(ga&gb)/max(1,len(ga|gb))
   if sim>=.55 and min(len(norm(rows[a]['claim'])),len(norm(rows[b]['claim'])))>=10:
    candidates.append((-sim,a,b))
 for negative_sim,a,b in sorted(candidates)[:2]:
  if (a,b) in seen:continue
  seen.add((a,b));raw.append({'support_id':rows[a]['id'],'refute_id':rows[b]['id'],'support_claim':rows[a]['claim'],'refute_claim':rows[b]['claim'],'evidence':[list(e) for e in coords],'bigram_jaccard':-negative_sim})
needed={p for r in raw for p,s in r['evidence']};pages={}
for line in (ROOT/'wiki_pages.jsonl').open():
 p=json.loads(line)
 if p['id'] not in needed:continue
 sentences={}
 for rawline in p['lines'].split('\n'):
  v=rawline.split('\t')
  if len(v)>=2 and v[0].isdigit() and v[1].strip():sentences[int(v[0])]=v[1].strip()
 pages[p['id']]=sentences
pairs=[r for r in raw if all(s in pages.get(p,{}) for p,s in r['evidence'])]
for r in pairs:
 r['evidence_text']=[{'page':p,'sid':s,'text':pages[p][s]} for p,s in r['evidence']]
 r['claim_edits']=[{'old':norm(r['support_claim'])[a:b],'new':norm(r['refute_claim'])[c:d]} for tag,a,b,c,d in difflib.SequenceMatcher(None,norm(r['support_claim']),norm(r['refute_claim'])).get_opcodes() if tag!='equal']
 r['verification']='Official train supports/refutes labels share the identical readable complete annotated evidence group; semantics not independently guaranteed.'
(OUT/'train_pairs.json').write_text(json.dumps(pairs,ensure_ascii=False,indent=2)+'\n')
rng=random.Random(2026);sample=rng.sample(pairs,min(100,len(pairs)))
with (OUT/'audit_100.csv').open('w') as f:
 fields=['support_id','refute_id','support_claim','refute_claim','claim_edits','evidence','evidence_text','human_review_status'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in sample:w.writerow({**{k:r[k] for k in fields[:4]},'claim_edits':json.dumps(r['claim_edits'],ensure_ascii=False),'evidence':json.dumps(r['evidence'],ensure_ascii=False),'evidence_text':json.dumps(r['evidence_text'],ensure_ascii=False),'human_review_status':'pending independent semantic audit'})
summary={'source':'train.jsonl only','n_train_rows':len(rows),'n_pairs':len(pairs),'n_sources':len({p for r in pairs for p,s in r['evidence']}),'audit_sample_n':len(sample),'min_jaccard':.55,'max_pairs_per_evidence_group':2,'independent_semantic_verification':False}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
