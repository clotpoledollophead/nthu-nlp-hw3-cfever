"""Extend evidence-backed qualitative judgments to archived submissions; not test truth."""
import collections,csv,itertools,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];ARC=ROOT/'bert_student_output/past_submissions';OUT=ROOT/'analysis/final_candidates_error_review';OUT.mkdir(exist_ok=True)
claims={r['id']:r['claim'] for r in [json.loads(l) for l in (ROOT/'test.jsonl').open()]};expected=list(claims)
paths={str(i):ARC/f'submission-{i}.csv' for i in range(1,10)}
paths.update({'10-training':ARC/'submission-10.csv','10b':ARC/'submission-10b.csv','10-preselect200':ARC/'submission-10-preselect200.csv'})
subs={}
for name,path in paths.items():
 if not path.exists():continue
 rows=list(csv.DictReader(path.open()));assert [int(r['id']) for r in rows]==expected
 subs[name]={int(r['id']):r for r in rows}
old=json.loads((ROOT/'analysis/test_prediction_review/manual_findings.json').read_text());wiki=json.loads((ROOT/'analysis/test_prediction_review/cited_wiki_pages.json').read_text())
new=[
(18458,'refutes','high','quantifier contradiction',[('容祖兒',0)],'The source says twelve wins of this award; the claim says exactly one. The other true biographical details do not resolve that contradiction.'),
(30161,'supports','high','supported paraphrase',[('咸豐帝',3)],'The source gives temple name Wenzong, shortened posthumous name Xian Emperor, and burial in Dingling of the Eastern Qing Tombs. 長眠於 paraphrases 葬於.'),
(13818,'refutes','high','entity type substitution',[('大龍湫',0),('大龍湫',2)],'Dalongqiu is a waterfall with a 192-metre drop, not a city with the largest wealth gap. Shared numerical text masks an entity/type change.'),
(31101,'refutes','high','entity attribute substitution',[('加拿大',14)],'For the 1931 independence event the source explicitly names King George V. The claim instead says the contemporary British queen.'),
(20964,'supports','high','broad category paraphrase',[('獨家保鑣',1),('獨家保鑣',3)],'The work is produced by the named company and broadcast on television channels; 電視節目 is a broader compatible description, not a conflicting medium.'),
(24627,'supports','high','supported generalization',[('獨家保鑣',1),('獨家保鑣',2)],'The source explicitly gives Xie Jia-jian as a lead actor and the audiovisual production company; the generic production-company description is supported.'),
(12108,'refutes','high','district substitution',[('聖母無原罪主教座堂_(臺灣)',0)],'The identified cathedral is in Datong District, not Shilin. Its designation as Taipei’s first Catholic church does not support Shilin’s first church.'),
(20465,'refutes','medium','medium substitution',[('魔塵',0)],'The supplied passage identifies the work as a comic series, while the claim calls it a film series. This is likely a constructed medium swap, though that sentence alone does not exclude a separate adaptation.'),
(31055,'NOT ENOUGH INFO','medium','unsupported specificity',[('加拿大',8)],'The source supports Indigenous inhabitants in Canada 1400 years ago but does not establish the added 南海 qualifier. Generic Indigenous inhabitants is insufficient for this more specific claim; other corpus passages could change the judgment.'),
(16954,'NOT ENOUGH INFO','medium','role confusion and missing entailment',[('慾望城市',1),('莎拉·潔西卡·帕克',1)],'The cited passages identify award-winning acting in the series and separately mix the series/film descriptions. They do not establish the claim’s director role. This is suspicious, but absence of that role in these passages alone is not a proof of contradiction.'),
]
judgments=list(old)
for id,label,conf,pattern,coords,reason in new:
 assert id not in {r['id'] for r in judgments}
 judgments.append({'id':id,'claim':claims[id],'reasoned_label':label,'confidence':conf,'pattern':pattern,'reasoning':reason,'evidence':[{'page':p,'sentence_id':sid,'text':wiki[p][str(sid)]} for p,sid in coords]})
for r in judgments:
 r['current_labels']={name:s[r['id']]['predicted_label'] for name,s in subs.items()}
 r['likely_wrong_submissions']=[name for name,label in r['current_labels'].items() if label!=r['reasoned_label']]
 r['final_candidates_both_disagree']=all(r['current_labels'][v]!=r['reasoned_label'] for v in ['4','6'])
 r['source_note']='Qualitative judgment from supplied wiki snapshot; not official test annotation.'
(OUT/'judgments.json').write_text(json.dumps(judgments,ensure_ascii=False,indent=2)+'\n')
fields=['id','claim','reasoned_label','confidence','pattern','reasoning','likely_wrong_submissions','final_candidates_both_disagree',*['sub'+v for v in subs],'source_coordinates']
with (OUT/'possible_test_errors.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in judgments:w.writerow({**{k:r[k] for k in ['id','claim','reasoned_label','confidence','pattern','reasoning','final_candidates_both_disagree']},'likely_wrong_submissions':','.join(r['likely_wrong_submissions']),**{'sub'+v:l for v,l in r['current_labels'].items()},'source_coordinates':json.dumps([[e['page'],e['sentence_id']] for e in r['evidence']],ensure_ascii=False)})
common=[r for r in judgments if r['confidence']=='high' and r['final_candidates_both_disagree']]
summary={'test_n':len(claims),'submission_variants':list(subs),'judged_cases':len(judgments),'confidence_counts':dict(collections.Counter(r['confidence'] for r in judgments)),'high_confidence_shared_flags_sub4_sub6':[r['id'] for r in common],'high_confidence_flags_by_submission':{v:sum(r['confidence']=='high' and v in r['likely_wrong_submissions'] for r in judgments) for v in subs}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text='''# Possible prediction errors — updated 2026-11-08

Compared IDs and labels for all 6000 test claims across the archived submission variants. Extended the previous source-text judgments with 10 new cases. This is a targeted manual review, not exhaustive test labeling. Hidden Kaggle labels and accepted evidence sets remain unavailable. No submission file was changed, and no pseudo-test labels were used for training.

An entry is a possible error, not confirmed wrong. High/medium confidence is qualitative. Disagreement is used to find review candidates, never as proof. NEI cannot be proved from absence in a small retrieved set; role/occupation substitutions can be ambiguous, so explicit contradictions are stronger evidence than missing details.

## Shared risks in the proposed final candidates (4 and 6)

'''
text+=f"There are **{len(common)} high-confidence shared flags in this deliberately selected reviewed set**. This is not an estimate of either submission's error rate or final-selection superiority.\n\n"
for r in common:
 text+=f"### ID {r['id']}\n\n{r['claim']}\n\nSub4: **{r['current_labels']['4']}**; sub6: **{r['current_labels']['6']}**; reasoned label: **{r['reasoned_label']}**.\n\n{r['reasoning']}\n\n"
 for e in r['evidence']:text+=f"- `{e['page']} [{e['sentence_id']}]`: {e['text']}\n"
 text+='\n'
text+='''## What the flags suggest

- Numerals often match while the relation or quantifier changes: twelve wins versus exactly one; king versus queen; waterfall height versus a city’s inequality.
- Both final candidates can miss straightforward supports paraphrases and call them NEI. This does not mean all NEI predictions should be shifted toward supports.
- Shared true clauses can mask one false clause; the full claim needs verification.
- Later submissions sometimes fix shared final-candidate errors, but also introduce different errors. The reviewed set is biased and cannot justify switching final selections on its counts alone.
- The earlier unanimous mistakes (IDs6921 and8668) show why model agreement is not proof of correctness.

## Measured dev errors versus inferred test errors

Actual dev mistakes have gold labels. The existing all-claim analysis gives sub6 refutes recall71.7%, with190 refutes→NEI and132 NEI→refutes errors; sub8 has196 refutes→NEI. Use these measured errors for training/validation design. Treat the test judgments here only as qualitative hypotheses about failure patterns.

For every reviewed case and every later submission, filter `possible_test_errors.csv`. Full source text is preserved in `judgments.json`. `summary.json` records scope and shared flags. Older judgments are carried forward with their original confidence; they remain provisional rather than becoming ground truth through repetition.
'''
(OUT/'REPORT.md').write_text(text)
print(json.dumps(summary,ensure_ascii=False,indent=2))
for r in common:print(r['id'],r['current_labels']['4'],r['current_labels']['6'],'=>',r['reasoned_label'],r['claim'])
