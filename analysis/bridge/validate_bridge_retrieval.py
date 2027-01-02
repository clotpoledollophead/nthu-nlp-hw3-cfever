"""Fast structural and pure-function tests; never runs real model inference."""
import ast,importlib.util,json
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('bridge',ROOT/'analysis/bridge/bridge_retrieval.py');bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
index={'AuthorAlpha':['AuthorAlpha'],'中國':['中國'],'OtherLongerEntity':['OtherLongerEntity']}
def matches(text):
 return {title:(text.index(title),len(title)) for title in index if title in text}
lookup=lambda p,s:'BookX was written by AuthorAlpha in 中國.'
plan=bridge.propose_bridges('BookX的作者出生於CityY',[(2.,'BookX',0)],['BookX'],index,matches,lookup)
assert plan['exact_pages']==['AuthorAlpha'] and len(plan['entities'])==1
assert plan['entities'][0]['query'].startswith('AuthorAlpha ')
assert 'was written by' not in plan['entities'][0]['query']
fallback=bridge.propose_bridges('BookX的作者出生於CityY',[(2.,'BookX',0)],['BookX','AuthorAlpha'],index,matches,lookup)
assert not fallback['exact_pages'] and len(fallback['fallback_queries'])==1
assert bridge.propose_bridges('BookX由AuthorAlpha創作',[(2.,'BookX',0)],['BookX'],index,matches,lookup)['entities']==[]
assert bridge.propose_bridges('claim',[],[],index,matches,lookup)['entities']==[]
assert bridge.missing_clause('這本書由作者甲創作，但是作者甲不是出生於城市乙','這本書由作者甲創作')=='作者甲不是出生於城市乙'
assert bridge.merge_bridge_pages(['old'],['old','new1'],['new1','new2','new3'],2)==['new1','new2']
original=[(2.,'Z',0),(2.,'A',0),(1.,'B',1)]
assert bridge.merge_scored_evidence(original,[])==original
merged=bridge.merge_scored_evidence(original,[(3.,'C',0),(0.,'Z',0)])
assert len(merged)==4 and merged[0]==(3.,'C',0) and merged[1:3]==original[:2]
path=ROOT/'NLP_HW3_NTHU_115065538_submission11b.ipynb';n=nbformat.read(path,as_version=4);nbformat.validate(n)
for i,c in enumerate(n.cells):
 if c.cell_type=='code':
  tree=ast.parse(c.source);compile(tree,f'cell{i}','exec');assert not c.outputs and c.execution_count is None
  for x in ast.walk(tree):
   if isinstance(x,ast.Call):
    name=ast.unparse(x.func)
    assert name not in ['train_pair_model','torch.optim.AdamW'] and not name.endswith(('.backward','.save_pretrained','.step')),(i,name)
ns={'Path':Path};exec(n.cells[3].source,ns)
assert ns['DENSE_PAGES']==20 and ns['SENT_PRESELECT']==100 and ns['EXPERIMENT_TAG']=='submission-11b'
control={'Path':Path};exec(n.cells[3].source.replace('ENABLE_BRIDGE_RETRIEVAL = True','ENABLE_BRIDGE_RETRIEVAL = False'),control)
assert control['EXPERIMENT_TAG']=='submission-11b-control' and control['PINNED_CLASSIFIERS']==ns['PINNED_CLASSIFIERS']
assert 'old + new for old, new in zip(candidates, extra)' in n.cells[26].source
assert 'gold_used_for_routing' in n.cells[26].source
assert 'coverage_transitions' in n.cells[38].source
print('PASS: bridge entity extraction, generic/already-mentioned filtering, exact/fallback paths, clause negation preservation, page caps, candidate dedup and stable ties; notebook schema/code, exact artifact preflight, control naming, and no training calls. Full inference not run.')
