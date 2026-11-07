"""Render manually reasoned judgments; these are not hidden test labels."""
import collections,csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'analysis/test_prediction_review'
dossiers={r['id']:r for r in json.loads((OUT/'dossiers.json').read_text())};wiki=json.loads((OUT/'cited_wiki_pages.json').read_text())
# id, reasoned label, confidence, failure pattern, source coordinates, reasoning
judgments=[
(9660,'refutes','high','entity substitution',[('中國皇帝',1)],'The title 皇帝 is explicitly credited to Qin Shi Huang in 221 BCE, not Shennong.'),
(7874,'refutes','high','compound claim contradiction',[('新槐站',1),('新槐站',2)],'The station was built in 1960 and subsequently abandoned. Matching the railway bureau and class does not support the added claim that construction is unfinished.'),
(29427,'supports','high','multi-page geographic join',[('臺中州立林業試驗場',0),('埔里街',0)],'The forestry station was established in June 1939 and had a Puli branch; Puli Street belonged to Nenggao District. The district is inferred by joining two source sentences.'),
(26152,'refutes','high','entity substitution',[('彼得·柴可夫斯基',4),('彼得·柴可夫斯基',5)],'At age 22 he entered Saint Petersburg Conservatory, not Juilliard. The correct birthplace does not rescue the incorrect school.'),
(26156,'refutes','high','entity substitution',[('彼得·柴可夫斯基',4),('彼得·柴可夫斯基',5)],'Same school substitution as ID 26152: Saint Petersburg Conservatory, not Juilliard.'),
(3386,'supports','high','paraphrase',[('秦腔',3),('文化大革命',0)],'The source explicitly says the 1966 Cultural Revolution severely damaged Qinqiang; 式微 is a reasonable paraphrase of this decline.'),
(3382,'supports','high','paraphrase',[('秦腔',3)],'The source directly links the 1966 Cultural Revolution to severe harm and decline of Qinqiang.'),
(17330,'supports','high','paraphrase',[('二二八事件',23)],'The source explicitly includes elites unconnected to the protests among those arrested, executed, or disappeared.'),
(6753,'supports','high','multi-sentence join',[('伊阿珀託斯',5),('厄庇墨透斯',3),('普羅米修斯',1)],'The source lists four children including Prometheus and separately identifies the family relationship. This is not an unknown relation.'),
(7728,'refutes','high','negation and adjective swap',[('釣魚臺列嶼',0),('釣魚臺列嶼',1)],'The claim says thick soil and small waves; the source explicitly says soil is not thick and waves are large.'),
(10279,'refutes','high','scope contradiction',[('加拿大威士忌',0),('加拿大威士忌',3)],'The source says manufactured only in Canada. Made from grain is correct, but worldwide production directly conflicts with only-in-Canada.'),
(31052,'refutes','high','temporal contradiction',[('加拿大',8),('加拿大歷史',1)],'The supplied corpus describes Indigenous inhabitants 1400 years ago and settlement much earlier, contradicting the claim of no inhabitants over a thousand years ago.'),
(8655,'refutes','high','temporal and spatial relation',[('臺北市客家文化主題公園',0),('臺北市客家文化主題公園',1)],'The museum closed in 2008 and its former site became the park; the claim instead says a museum opened in 2008 next door.'),
(11739,'refutes','high','family relation',[('普羅米修斯',1),('伊阿珀託斯',6)],'Iapetus is identified as Prometheus’s father, not stepfather. The human-ancestor portion is separately supported.'),
(27286,'refutes','high','type contradiction',[('四碘化二磷',0)],'The claim calls P2I4 an organic compound; the source explicitly calls it inorganic. This is sufficient to refute the compound claim without judging the oxidation clause.'),
(20400,'supports','high','table field and arithmetic',[('臺北市立永春高級中學',45),('臺北市立永春高級中學',65)],'The school is in Xinyi District and has about 1650 students; 1650 is greater than 1000.'),
(20401,'supports','high','table field join',[('臺北市立永春高級中學',45),('臺北市立永春高級中學',65)],'The address is Songshan Road in Xinyi District and the student count is approximately 1650, exactly matching the claim.'),
(21732,'supports','high','table field join',[('ATA航空_(伊朗)',18),('ATA航空_(伊朗)',27),('ATA航空_(伊朗)',28)],'The local source supplies the 2010 founding date, Iranian identity, and domestic/Middle-East/European services.'),
(11288,'refutes','high','type contradiction',[('二胡',0),('二胡',1),('二胡',6)],'Erhu is a bowed string instrument, not a wind instrument. Two strings and wooden construction do not make the whole claim true.'),
(10053,'supports','high','date join',[('世界狂犬病日',0),('世界狂犬病日',2)],'The source expressly links September 28 to the death date of the first rabies-vaccine inventor.'),
(26593,'supports','high','date arithmetic',[('漢南君',1),('漢南君',2)],'Exiled in 1455 and died ill in 1459 aged thirty. 1459 minus 1455 equals four.'),
(9403,'refutes','high','family order',[('蝶戀花',0),('梁簡文帝',0)],'The poet is Xiao Gang, explicitly the third son of Emperor Wu, whereas the claim calls him the eldest son.'),
(9305,'supports','high','table field join',[('聯合國祕書處',2),('聯合國祕書長',18)],'The Secretary-General heads the Secretariat; the style field explicitly supplies 閣下.'),
(28433,'refutes','high','location substitution',[('南投縣私立三育高級中學',54)],'The school is in Yuchi Township, not Shuili Township. This explicit mismatch refutes the claim regardless of its founding-date clause.'),
(5068,'refutes','high','negation',[('冰島語',5)],'The source explicitly says Icelandic speakers can readily read and understand the old literature; the claim denies that implication.'),
(27828,'supports','high','calendar conversion',[('歸屬感_(專輯)',0)],'ROC year 93 is 2004 (93 + 1911); the source dates this Mandarin-language album to April 23, 2004.'),
(11738,'refutes','high','relation reversal',[('普羅米修斯',1),('伊阿珀託斯',6)],'The source describes Iapetus as a human ancestor, not a descendant.'),
(10541,'supports','high','direct support',[('象山_(臺北市)',0)],'One sentence explicitly supplies both Xinyi District and naming after the elephant-like mountain shape.'),
(30044,'supports','high','direct support',[('臺灣省_(消歧義)',7)],'The claim explicitly asks for one definition; the disambiguation entry supplies the claimed-but-not-administered PRC provincial unit.'),
(22981,'supports','high','direct support',[('駐瑞士臺北文化經濟代表團',34)],'The source expressly lists promoting bilateral relations and emergency assistance for nationals abroad.'),
(30073,'refutes','high','physical units',[('胡卡爾河',0)],'The source gives 49.22 cubic metres per second. The claim changes the unit to square metres; area and volume are not interchangeable.'),
(30074,'refutes','high','physical units',[('胡卡爾河',0)],'Rounding 49.22 to nearly 50 does not fix the wrong square-metre unit; the source uses cubic metres per second.'),
(30078,'refutes','high','physical units',[('胡卡爾河',0)],'Regardless of the extra west-side detail, square metres per second does not match the supplied volumetric discharge in cubic metres per second.'),
(30077,'refutes','high','physical units',[('胡卡爾河',0)],'492200 square centimetres is not a unit conversion of 49.22 cubic metres: it changes dimensionality.'),
(16790,'refutes','high','compound claim contradiction',[('上呼吸道感染',7)],'The source says symptoms are similar BUT treatments differ. The claim incorrectly makes both similar.'),
(30574,'refutes','high','bounds and dates',[('茨沃爾弗科費爾山',0)],'The source gives 3094 m and first ascent on September 28, 1874, contradicting both under 3000 m and an ascent before 1874.'),
(3463,'refutes','high','relation reversal',[('燕山大學',59),('燕山大學',62)],'The management school merged INTO Yanshan University in 2000, not split out of it. The 2014 joint-development clause is supported but does not fix that reversal.'),
(9069,'refutes','high','object substitution',[('犀渠',5),('犀渠',6)],'The later object is a rhinoceros-hide shield (盾牌), not a nameplate (名牌).'),
(27074,'refutes','high','temporal scope',[('貝尼託·墨索里尼',1),('貝尼託·墨索里尼',24)],'The source says he was rescued from confinement and subsequently headed another government; this contradicts confinement in one villa for the rest of his life.'),
(26703,'refutes','high','date substitution',[('臺灣周遊唱歌',0),('臺灣周遊唱歌',1)],'The source dates publication to February 20, 1910, not 2000.'),
(24665,'supports','medium','numeric normalization',[('臺北鐵路地下化專案',2)],'The amount 一千七百四十一億 matches 1,741 億. The source says total project expenditure; the extra 核定 wording is not separately established here.'),
(24625,'supports','high','multi-sentence join',[('獨家保鑣',1),('獨家保鑣',2)],'Both the production company and Xie Jia-jian’s starring role are explicitly supplied.'),
(19217,'supports','high','direct support',[('臺中清泉崗機場',49),('臺中清泉崗機場',50)],'The source calls it a major US Far East air base during the Cold War and a dedicated ROC/US military airport, supporting the claim of important support for the US military.'),
(4676,'refutes','high','universal negation',[('于化虎',8)],'The film protagonist is explicitly based on Yu Huahu, refuting the claim that no screen work ever used him.'),
(23179,'supports','high','date arithmetic',[('張志新',2)],'The supplied source explicitly states six years of imprisonment, 1969–1975, ending in execution.'),
(29103,'supports','high','ratio calculation',[('阿登施泰特',1)],'Male/female × 100 = 501/509 × 100 = 98.4283, approximately 98.43; 509 women exceed 501 men.'),
(30159,'refutes','high','entity substitution',[('咸豐帝',3)],'The burial is in Dingling (定陵), not Changling (昌陵). The matching temple name and posthumous name do not rescue the wrong tomb.'),
(7357,'refutes','high','temporal qualifier',[('敏迷龍屬',7)],'The source says Minmi formerly held the shortest-name record and lists shorter later names; the claim incorrectly says it still holds it.'),
(8824,'supports','high','direct support',[('地獄新娘_(1965年電影)',0)],'The source explicitly identifies the 1965 Taiwanese-language film and director Xin Qi. Taiwanese-language film reasonably satisfies the broader dialect-film description.'),
(19457,'supports','high','entity-specific evidence',[('科林斯_(喬治亞州沃克縣)',0),('科林斯_(喬治亞州沃克縣)',1)],'The FULL correct Walker County article supplies both location and unknown area/population. Other Collins pages are distractors, not necessary evidence.'),
(19461,'supports','high','entity-specific evidence',[('科林斯_(喬治亞州沃克縣)',0),('科林斯_(喬治亞州沃克縣)',1)],'Same claim as ID 19457; the correct article itself explicitly states area and population are unknown.'),
(11096,'refutes','high','none versus ordered entitlement',[('奧斯卡王子_(斯科訥公爵)',0),('奧斯卡王子_(斯科訥公爵)',2)],'The source calls him third in succession and explains his lower priority than his sister. Lower priority is not no succession right.'),
(6921,'refutes','high','exception and contrast',[('冠蕉鵑',2)],'The source explicitly says parrots are green due to structural coloration, NOT green pigment. The claim incorrectly groups parrots with the pigment-bearing bird. All six submissions agree on the wrong supports label.'),
(8668,'refutes','high','entity type',[('中芯國際',50),('中芯國際',52)],'The supplied text identifies SMIC as a manufacturing enterprise, while the claim calls that same entity a manufactured product. All six label supports despite the enterprise/product substitution.'),
(19749,'refutes','high','historical date',[('臺中清泉崗機場',49),('臺中清泉崗機場',32)],'The source places airport opening in the Japanese colonial period (1936), not the much earlier Zheng administration.'),
(25655,'refutes','high','future versus present',[('臺南市市民卡',0),('臺南市市民卡',2)],'The source says health-information management is planned for the future. The claim incorrectly says it is already available.'),
(21260,'refutes','high','entity and country',[('檀君陵',0)],'The supplied article places the tomb in the DPRK, not the Republic of Korea.'),
(28154,'refutes','high','polarity reversal',[('臺灣阿片特許問題',4)],'The source says ostracism rather than praise, and the granddaughter alleges an imposture rather than calling it a masterpiece.'),
(3527,'refutes','high','mixture versus compound',[('溶液',0),('溶液',1)],'The source calls a solution a homogeneous mixture, not a compound. Dissolved pure substances do not make the resulting mixture a chemical compound.'),
(26598,'NOT ENOUGH INFO','medium','unsupported specificity',[('漢南君',2)],'The supplied article says died of illness, which neither establishes nor rules out cancer. Refutes is too strong from this evidence alone.'),
(20335,'NOT ENOUGH INFO','medium','unsupported specificity',[('李書福',1),('吉利汽車',0)],'The source gives a Master of Science, not specifically a physics master’s degree. Science does not entail physics; no explicit conflicting field is supplied.'),
(12228,'NOT ENOUGH INFO','medium','placeholder',[],'PLACEHOLDER'),
]
# Remove reserved placeholder; manual judgments above are the complete authored set.
judgments=[j for j in judgments if j[0]!=12228]
records=[]
for id,label,conf,pattern,coords,reason in judgments:
 d=dossiers[id];sources=[]
 for page,sid in coords:
  text=wiki[page][str(sid)];assert text
  sources.append({'page':page,'sentence_id':sid,'text':text})
 wrong=[i+1 for i,l in enumerate(d['labels']) if l!=label]
 assert wrong,(id,'No submission differs')
 records.append({'id':id,'claim':d['claim'],'reasoned_label':label,'confidence':conf,'pattern':pattern,'reasoning':reason,'submission_labels':{str(i+1):l for i,l in enumerate(d['labels'])},'likely_wrong_submissions':wrong,'evidence':sources,'status':'manual inference, not official test answer'})
(OUT/'manual_findings.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
with (OUT/'likely_errors.csv').open('w') as f:
 fields=['id','claim','reasoned_label','confidence','pattern','likely_wrong_submissions','sub1','sub2','sub3','sub4','sub5','sub6','reasoning','source_coordinates']
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for r in records:
  w.writerow({'id':r['id'],'claim':r['claim'],'reasoned_label':r['reasoned_label'],'confidence':r['confidence'],'pattern':r['pattern'],'likely_wrong_submissions':','.join(map(str,r['likely_wrong_submissions'])),'reasoning':r['reasoning'],'source_coordinates':json.dumps([[e['page'],e['sentence_id']] for e in r['evidence']],ensure_ascii=False),**{f'sub{i}':r['submission_labels'][str(i)] for i in range(1,7)}})
counts={i:sum(i in r['likely_wrong_submissions'] and r['confidence']=='high' for r in records) for i in range(1,7)}
lines=['# Manual test-prediction review — 2026-11-07','',
'Compared all 6000 rows across submissions 1–6: 1215 claims have at least one label disagreement; 275 differ between submissions 4 and 6. Screened the 4-vs-6 disagreement dossiers and additionally inspected 69 unanimous-supports claims containing negation, quantifiers, or comparison words. This is a targeted review, not an exhaustive manual labeling of 6000 claims.','',
'Judgments below are my reasoning from the supplied Wikipedia snapshot, not hidden Kaggle answers. A different label is a likely error, not a confirmed leaderboard mistake. Evidence IDs are local wiki sentence coordinates; test annotations and accepted evidence groups are unavailable. No submission CSV was edited.','',
f"Recorded {len(records)} reasoned cases: {sum(r['confidence']=='high' for r in records)} high-confidence and {sum(r['confidence']=='medium' for r in records)} medium-confidence. These counts describe the reviewed subset and cannot estimate or rank full submission accuracy.",'',
'| Submission | High-confidence likely label errors identified in this subset |','|---|---:|']
lines += [f'| {i} | {counts[i]} |' for i in range(1,7)]
lines+=['','## Main findings','',
'- Models often accept the true parts of a compound claim and ignore the altered school, date, relation, or measurement unit.','- Genuine supports are frequently labeled NEI even when a sentence directly states the fact.','- Numeric reasoning includes unit dimensions, ROC/Gregorian conversion, year differences, and ratios—not just digit matching.','- Multi-page joins and infobox fields cause errors. The Collins cases show that the correct article may contain the needed fact even when the selected evidence comes from similarly named places.','- Unanimity is not a correctness guarantee: IDs 6921 (parrot pigment) and 8668 (enterprise versus product) are likely wrong in all six submissions.','- Unsupported detail must be distinguished from explicit contradiction: illness does not refute cancer, and a science degree does not establish a physics degree.','',
'## Individual findings','']
short={'supports':'S','refutes':'R','NOT ENOUGH INFO':'N'}
for r in records:
 lines += [f"### ID {r['id']} — {r['confidence']} confidence",'',r['claim'],'',f"**My label:** {r['reasoned_label']}. **Likely wrong submissions:** {', '.join(map(str,r['likely_wrong_submissions']))}.",f"Labels 1–6 (S=supports, R=refutes, N=NEI): {' / '.join(short[r['submission_labels'][str(i)]] for i in range(1,7))}.",'',r['reasoning'],'']
 for e in r['evidence']:lines += [f"- `{e['page']} [{e['sentence_id']}]`: {e['text']}"]
 lines+=['']
lines+=['## Limits and appropriate use','',
'Corpus-relative truth matters: do not silently replace the provided snapshot with current world facts. Some source passages are incomplete or internally questionable. An unlisted case was not judged correct. A plausible NEI decision cannot be proved by failing to find evidence in a small retrieved set. High confidence is qualitative, not a calibrated probability.','',
'These test-based judgments should guide error categories and train/dev ablations. They are not ground truth and should not be added to training as labeled examples or used to claim measured test accuracy. No alternative submission was generated.','',
'Files: `likely_errors.csv` for filtering; `manual_findings.json` for full source text and reasoning; `dossiers.json` for all claims and unioned submitted evidence. `write_findings.py` stores the authored judgments, while `prepare_test_review.py` reconstructs the dossier inputs.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('Recorded',len(records),'cases; high-confidence errors by submission:',counts)
print('Sub6 patterns:',dict(collections.Counter(r['pattern'] for r in records if 6 in r['likely_wrong_submissions'])))
