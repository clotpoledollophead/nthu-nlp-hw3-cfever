"""Fast tests of constrained evidence selection; no real inference."""
import ast,importlib.util,random
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('bounded',ROOT/'analysis/bridge/bounded_bridge_selection.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);select=mod.bounded_bridge_selection
original=[(10.,'A',0),(8.,'B',0),(6.,'C',0),(4.,'D',0),(2.,'E',0),(1.,'F',0)]
r,a=select(original,[(20.,'new1',0),(19.,'new2',0)]);assert a['accepted'] and len(set((p,s) for _,p,s in r[:5])&set((p,s) for _,p,s in original[:5]))==4
assert ('A',0) in [(p,s) for _,p,s in r[:5]] and ('new2',0) not in [(p,s) for _,p,s in r[:5]]
r,a=select(original,[(2.5,'new',0)]);assert not a['accepted'] and r[:5]==original[:5]
r,a=select(original,[(2.6,'new',0)]);assert a['accepted']
r,a=select(original,[(50.,'A',0)]);assert not a['accepted'] and r==original
r,a=select([],[(3.,'x',0),(2.,'y',0)]);assert len(r)==1
r,a=select(original[:1],[(20.,'x',0),(19.,'y',0)]);assert len(r)==2 and sum(p in ['x','y'] for _,p,s in r)==1
rng=random.Random(2026)
for n in range(9):
 for k in range(9):
  old=sorted([(rng.random()*10,f'p{i}',i) for i in range(n)],reverse=True)
  new=sorted([(rng.random()*10,f'q{i}',i) for i in range(k)],reverse=True)
  rank,audit=select(old,new);top=rank[:5];coords={(p,s) for _,p,s in top};oldcoords={(p,s) for _,p,s in old}
  assert len(coords)==len(top) and len(coords-oldcoords)<=1
  if old:assert (old[0][1],old[0][2]) in coords
  if len(old)>=5:assert len(coords & {(p,s) for _,p,s in old[:5]})>=4
  if not audit['accepted']:assert rank[:5]==old[:5]
n=nbformat.read(ROOT/'NLP_HW3_NTHU_115065538_submission12.ipynb',as_version=4);nbformat.validate(n)
for i,c in enumerate(n.cells):
 if c.cell_type=='code':
  tree=ast.parse(c.source);compile(tree,f'cell{i}','exec');assert not c.outputs and c.execution_count is None
  for x in ast.walk(tree):
   if isinstance(x,ast.Call):
    name=ast.unparse(x.func);assert name not in ['train_pair_model','torch.optim.AdamW'] and not name.endswith(('.backward','.step','.save_pretrained'))
ns={'Path':Path};exec(n.cells[3].source,ns);assert ns['EXPERIMENT_TAG']=='submission-12' and ns['BRIDGE_REPLACE_MARGIN']==.5 and ns['DENSE_PAGES']==20
control={'Path':Path};exec(n.cells[3].source.replace('ENABLE_BRIDGE_RETRIEVAL = True','ENABLE_BRIDGE_RETRIEVAL = False'),control);assert control['EXPERIMENT_TAG']=='submission-12-control'
assert 'bounded_bridge_selection(old, new, EVIDENCE_TOP_K, BRIDGE_REPLACE_MARGIN)' in n.cells[26].source
assert 'replacement_audits' in n.cells[26].source and 'vs-sub11b.json' in n.cells[38].source
print('PASS: strict-margin behavior, anchor protection, one-replacement/four-original guarantees, duplicate handling, short/empty pools and81 randomized pool-size cases; schema/code, exact artifact preflight, control names and no training calls. Full inference not run.')
