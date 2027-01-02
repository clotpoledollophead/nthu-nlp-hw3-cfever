"""Full dev error slicing and test uncertainty audit; no test labels inferred."""
import collections,csv,json,math,re
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/all_claims_review';OUT.mkdir(exist_ok=True)
LABELS=['supports','refutes','NOT ENOUGH INFO']
dev=[json.loads(l) for l in (ROOT/'dev.jsonl').open()];test=[json.loads(l) for l in (ROOT/'test.jsonl').open()]
cache_names=['chinese-roberta-wwm-ext-large_89e6f4896b5c','chinese-macbert-large_69f01f97f5e8','Erlangshen-Roberta-330M-NLI_94f07bc6ff83']
caches=[torch.load(ROOT/'bert_student_output'/f'cls_probs_{n}.pt',map_location='cpu',weights_only=True) for n in cache_names]
prob=np.mean([c['dev'].float().numpy() for c in caches],axis=0);pred=prob.argmax(1);y=np.array([LABELS.index(r['label']) for r in dev]);correct=pred==y;confidence=prob.max(1)
patterns={
 'negation':r'不是|並非|并非|沒有|没有|未曾|從未|从未|不曾|不能|不會|不会|無法|无法|不屬|不属|不包含|無人|无人',
 'exclusivity_or_universal':r'唯一|只有|僅有|仅有|所有|全部|全都|一律|任何|一直|一生',
 'comparison_or_extreme':r'最大|最小|最高|最低|最早|最晚|最長|最短|最多|最少|超過|超过|低於|低于|高於|高于|大於|大于|小於|小于|以上|以下|不足|不到|多於|少於',
 'explicit_time':r'\d{3,4}\s*年|民國|民国|世紀|世纪|年代|之前|之後|以前|以後|早於|晚於|目前|至今|現任|當時',
 'arabic_digits':r'\d',
 'chinese_numerals':r'[一二三四五六七八九十百千萬億兩]+(?:年|人|位|個|歲|公|次|卷|本|名|條|座|成)',
 'physical_units':r'平方|立方|公里|公尺|公分|釐米|厘米|千米|公斤|毫克|公頃|英畝|英亩|海拔|流量|水深|面積|面积|身高|體重|体重|人口密度',
 'family_relations':r'父親|母親|兒子|女兒|兄弟|姊|姐姐|妹妹|哥哥|弟弟|丈夫|妻子|繼父|祖父|祖母|外孫|長子|第三子|父母|子女|配偶',
 'organization_or_occupation':r'公司|大學|大学|學校|学校|學院|学院|政府|總統|总统|主席|教授|作家|詩人|演員|演员|歌手|將領|政治家|政治人物|導演|董事|首相|機構|机构',
 'geographic_terms':r'位於|位于|坐落|境內|境内|北部|南部|東部|西部|東北|東南|西北|西南|洲|地區|地区|縣|省|鄉|首都',
 'publication_or_media':r'《|》|出版|發行|发行|上映|播出|專輯|专辑|電視劇|电视剧|電影|电影|小說|小说',
 'causal_markers':r'因爲|因為|由於|由于|因此|導致|导致|使得|造成|所以',
 'multi_clause_punctuation':r'[，,；;]|而且|並且|以及|且|同時',
}
def features(row):
 claim=row['claim'];text=re.sub(r'\s+','',claim);f={k:bool(re.search(p,text)) for k,p in patterns.items()};f['length_80_plus']=len(text)>=80;f['length_under_30']=len(text)<30
 return f
features_dev=[features(r) for r in dev];features_test=[features(r) for r in test]
def wilson(k,n):
 if not n:return [None,None]
 z=1.96;p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [mid-rad,mid+rad]
classrec=[float(correct[y==i].mean()) for i in range(3)]
def describe(name,mask,kind):
 mask=np.asarray(mask,bool);n=int(mask.sum());k=int(correct[mask].sum());counts=[int((mask&(y==i)).sum()) for i in range(3)];expected=sum(c*(1-rec) for c,rec in zip(counts,classrec))
 return {'slice':name,'kind':kind,'n':n,'correct':k,'errors':n-k,'accuracy':k/n if n else None,'accuracy_wilson95':wilson(k,n),'expected_errors_from_class_mix':expected,'excess_errors_vs_class_mix':n-k-expected,'per_class':{l:{'n':counts[i],'recall':float(correct[mask&(y==i)].mean()) if counts[i] else None} for i,l in enumerate(LABELS)}}
slices=[]
for name in features_dev[0]:slices.append(describe(name,[r[name] for r in features_dev],'claim_text_indicator'))
for domain in sorted({r['domain'] for r in dev}):slices.append(describe(domain,[r['domain']==domain for r in dev],'domain'))
minsent=[];minpages=[]
for row in dev:
 if row['label']=='NOT ENOUGH INFO':minsent.append(None);minpages.append(None)
 else:
  minsent.append(min(len({(e[2],e[3]) for e in g}) for g in row['evidence']))
  minpages.append(min(len({e[2] for e in g}) for g in row['evidence']))
for name,mask in [('single_sentence_gold',[v==1 for v in minsent]),('multi_sentence_gold',[v is not None and v>1 for v in minsent]),('multi_page_gold',[v is not None and v>1 for v in minpages]),('single_page_gold',[v==1 for v in minpages])]:slices.append(describe(name,mask,'gold_evidence_structure'))
slices.append(describe('multi_sentence_single_page_gold',[s is not None and s>1 and p==1 for s,p in zip(minsent,minpages)],'gold_evidence_structure'))
for label in range(3):
 for name in ['negation','comparison_or_extreme','physical_units','explicit_time','multi_clause_punctuation']:
  slices.append(describe(LABELS[label]+' + '+name,[(y[i]==label) and f[name] for i,f in enumerate(features_dev)],'label_and_indicator'))
 for name,values in [('multi_sentence_gold',minsent),('multi_page_gold',minpages)]:
  if label!=2:slices.append(describe(LABELS[label]+' + '+name,[(y[i]==label) and v is not None and v>1 for i,v in enumerate(values)],'label_and_gold_structure'))
calibration=[]
for low,high in [(0,.6),(.6,.8),(.8,.9),(.9,.95),(.95,.99),(.99,1.00001)]:
 m=(confidence>=low)&(confidence<high);n=int(m.sum());calibration.append({'confidence_range':[low,min(high,1)],'n':n,'accuracy':float(correct[m].mean()) if n else None,'mean_confidence':float(confidence[m].mean()) if n else None,'errors':int((~correct[m]).sum())})
# Model performance for every slice, to distinguish a shared weakness from averaging effects.
memberrec=[]
for c,n in zip(caches,['roberta','macbert','erlangshen']):
 pr=c['dev'].argmax(1).numpy();memberrec.append({'model':n,'accuracy':float((pr==y).mean()),'recall':{l:float((pr[y==i]==i).mean()) for i,l in enumerate(LABELS)}})
# Source-group diagnostics require minimum sample size; these are correlated claim families.
sourcegroups=collections.defaultdict(list)
for i,row in enumerate(dev):
 if row['label']!='NOT ENOUGH INFO':
  for page in {e[2] for g in row['evidence'] for e in g}:sourcegroups[page].append(i)
sourceerrors=[]
for page,ix in sourcegroups.items():
 if len(ix)>=10:
  mask=np.zeros(len(dev),bool);mask[ix]=True;sourceerrors.append(describe(page,mask,'gold_source_family'))
subs={i:list(csv.DictReader((ROOT/f'bert_student_output/past_submissions/submission-{i}.csv').open())) for i in range(1,7)}
for rows in subs.values():assert [int(r['id']) for r in rows]==[r['id'] for r in test]
test_labels=np.array([[r['predicted_label'] for r in subs[i]] for i in range(1,7)])
anydis=np.array([len(set(test_labels[:,i]))>1 for i in range(len(test))]);latestdis=test_labels[3]!=test_labels[5]
testslices=[]
for name in features_test[0]:
 m=np.array([r[name] for r in features_test]);n=int(m.sum());testslices.append({'indicator':name,'n':n,'any_submission_disagreement_rate':float(anydis[m].mean()) if n else None,'sub4_sub6_disagreement_rate':float(latestdis[m].mean()) if n else None,'sub6_label_counts':dict(collections.Counter(test_labels[5,m]))})
# Only whitespace and punctuation normalization; lexical changes retained.
def normalized(c):return re.sub(r'[\s，,。.;；：:、！？!?「」『』“”"\u3000]','',c)
duplicates=collections.defaultdict(list)
for i,r in enumerate(test):duplicates[normalized(r['claim'])].append(i)
inconsistent=[]
for text,ix in duplicates.items():
 if len(ix)>1 and len(set(test_labels[5,ix]))>1:inconsistent.append({'claim_normalized':text,'ids':[test[i]['id'] for i in ix],'sub6_labels':test_labels[5,ix].tolist()})
summary={'dev_n':len(dev),'test_n':len(test),'dev_accuracy':float(correct.mean()),'dev_errors':int((~correct).sum()),'per_class_recall':dict(zip(LABELS,classrec)),'members':memberrec,'slices':slices,'confidence_calibration':calibration,'source_families_min_n10':sorted(sourceerrors,key=lambda r:(r['accuracy'],-r['n'])),'test_any_disagreement':int(anydis.sum()),'test_sub4_sub6_disagreement':int(latestdis.sum()),'test_slices':testslices,'test_duplicate_normalized_groups':sum(len(ix)>1 for ix in duplicates.values()),'test_sub6_duplicate_inconsistency_groups':inconsistent}
(OUT/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
with (OUT/'all_dev_claims.csv').open('w') as f:
 fields=['id','domain','claim','gold_label','predicted_label','correct','confidence','minimum_gold_sentences','minimum_gold_pages',*features_dev[0]];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for i,row in enumerate(dev):w.writerow({'id':row['id'],'domain':row['domain'],'claim':row['claim'],'gold_label':row['label'],'predicted_label':LABELS[pred[i]],'correct':bool(correct[i]),'confidence':float(confidence[i]),'minimum_gold_sentences':minsent[i],'minimum_gold_pages':minpages[i],**features_dev[i]})
with (OUT/'all_test_claims.csv').open('w') as f:
 fields=['id','claim',*[f'sub{i}' for i in range(1,7)],'any_label_disagreement','sub4_sub6_disagreement',*features_test[0]];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for i,row in enumerate(test):w.writerow({'id':row['id'],'claim':row['claim'],**{f'sub{j}':test_labels[j-1,i] for j in range(1,7)},'any_label_disagreement':bool(anydis[i]),'sub4_sub6_disagreement':bool(latestdis[i]),**features_test[i]})
for kind in ['domain','gold_evidence_structure','label_and_gold_structure','claim_text_indicator','label_and_indicator']:
 print('\n',kind)
 for r in sorted([r for r in slices if r['kind']==kind and r['n']>=30],key=lambda x:x['accuracy']):print(r['slice'],r['n'],round(r['accuracy'],4),r['errors'],'excess',round(r['excess_errors_vs_class_mix'],1))
print('\nCALIBRATION',calibration)
print('\nTEST DUPLICATE INCONSISTENCY',inconsistent)
print('\nSOURCE FAMILIES',[(r['slice'],r['n'],r['accuracy']) for r in summary['source_families_min_n10'][:10]])
