# Possible prediction errors — updated 2026-11-08

Compared IDs and labels for all 6000 test claims across the archived submission variants. Extended the previous source-text judgments with 10 new cases. This is a targeted manual review, not exhaustive test labeling. Hidden Kaggle labels and accepted evidence sets remain unavailable. No submission file was changed, and no pseudo-test labels were used for training.

An entry is a possible error, not confirmed wrong. High/medium confidence is qualitative. Disagreement is used to find review candidates, never as proof. NEI cannot be proved from absence in a small retrieved set; role/occupation substitutions can be ambiguous, so explicit contradictions are stronger evidence than missing details.

## Shared risks in the proposed final candidates (4 and 6)

There are **18 high-confidence shared flags in this deliberately selected reviewed set**. This is not an estimate of either submission's error rate or final-selection superiority.

### ID 29427

於1939年6月設立的臺中州立林業試驗場在臺中州能高郡設有埔里分場。

Sub4: **NOT ENOUGH INFO**; sub6: **refutes**; reasoned label: **supports**.

The forestry station was established in June 1939 and had a Puli branch; Puli Street belonged to Nenggao District. The district is inferred by joining two source sentences.

- `臺中州立林業試驗場 [0]`: 臺中州立林業試驗場爲臺灣日治時期臺中州的林業試驗機構 ， 設立於1939年6月 ， 本場位於臺中州廳構內 ， 並在埔里街大肚城設有埔里分場 。
- `埔里街 [0]`: 埔里街 ， 爲1920年 ~ 1945年間存在之行政區 ， 轄屬臺中州能高郡 ， 爲能高郡役所所在地 。

### ID 3386

無產階級文化大革命在1966年時發生，秦腔因此式微。

Sub4: **refutes**; sub6: **NOT ENOUGH INFO**; reasoned label: **supports**.

The source explicitly says the 1966 Cultural Revolution severely damaged Qinqiang; 式微 is a reasonable paraphrase of this decline.

- `秦腔 [3]`: 1966年無產階級文化大革命時 ， 全國的戲曲社廣受批鬥 ， 秦腔大受打擊 ， 如今殘存於陝西 、 甘肅 、 青海 、 寧夏 、 新疆的老年人口 。
- `文化大革命 [0]`: 無產階級文化大革命 ， 通稱文化大革命 、 簡稱文革 ， 是中華人民共和國曆史上的一場全國性政治運動 ， 於1966年5月16日 － 1976年10月6日間發生在中國大陸境內 。

### ID 3382

由於1966年的無產階級文化大革命，使得秦腔式微。

Sub4: **refutes**; sub6: **NOT ENOUGH INFO**; reasoned label: **supports**.

The source directly links the 1966 Cultural Revolution to severe harm and decline of Qinqiang.

- `秦腔 [3]`: 1966年無產階級文化大革命時 ， 全國的戲曲社廣受批鬥 ， 秦腔大受打擊 ， 如今殘存於陝西 、 甘肅 、 青海 、 寧夏 、 新疆的老年人口 。

### ID 17330

二二八事件中，有許多未參與的臺灣菁英，在同一時段遭到迫害。

Sub4: **refutes**; sub6: **NOT ENOUGH INFO**; reasoned label: **supports**.

The source explicitly includes elites unconnected to the protests among those arrested, executed, or disappeared.

- `二二八事件 [23]`: 二二八事件導致大量臺灣籍居民遭到逮捕 、 槍斃或失蹤 ， 包括無關抗爭的菁英人士 。

### ID 9305

聯合國祕書處的長官是聯合國祕書長，一般尊稱閣下。

Sub4: **refutes**; sub6: **NOT ENOUGH INFO**; reasoned label: **supports**.

The Secretary-General heads the Secretariat; the style field explicitly supplies 閣下.

- `聯合國祕書處 [2]`: 祕書處的首長是聯合國祕書長 ， 由大會任命 ， 一般也被視爲聯合國的行政首長 。
- `聯合國祕書長 [18]`: | style = 閣下

### ID 11738

普羅米修斯的父親伊阿珀託斯可以視爲人類後代。

Sub4: **supports**; sub6: **NOT ENOUGH INFO**; reasoned label: **refutes**.

The source describes Iapetus as a human ancestor, not a descendant.

- `普羅米修斯 [1]`: 他是大地之母蓋亞與烏拉諾斯的女兒忒彌斯與伊阿珀託斯的兒子 。
- `伊阿珀託斯 [6]`: 因此他可被看作是人類的始祖 （ 在希臘神話中 ， 人類是由普羅米修斯製造出來的 ） 。

### ID 30074

西班牙河流胡卡爾河所在地是伊比利半島，每秒有近50平方公尺水量流過。

Sub4: **supports**; sub6: **NOT ENOUGH INFO**; reasoned label: **refutes**.

Rounding 49.22 to nearly 50 does not fix the wrong square-metre unit; the source uses cubic metres per second.

- `胡卡爾河 [0]`: 胡卡爾河 （ 西班牙語 ： Río Júcar ） 是西班牙的河流 ， 位於伊比利亞半島 ， 流經昆卡省 、 阿爾瓦塞特省和華倫西亞 ， 河道全長 497.5 公里 ， 流域面積 21,579 平方公里 ， 平均流量每秒 49.22 立方米 。

### ID 9069

中國古代以爲犀渠爲喫人怪物，後來以犀牛皮做成的名牌也叫做犀渠。

Sub4: **NOT ENOUGH INFO**; sub6: **supports**; reasoned label: **refutes**.

The later object is a rhinoceros-hide shield (盾牌), not a nameplate (名牌).

- `犀渠 [5]`: 可見犀渠應是古代中國對犀牛的誤解 ， 錯認其爲食人怪物 。
- `犀渠 [6]`: 後來用犀皮製成的盾牌 ， 也稱作犀渠 。

### ID 29103

阿登施泰特的性別比約爲98.43，女性人數較多。

Sub4: **NOT ENOUGH INFO**; sub6: **refutes**; reasoned label: **supports**.

Male/female × 100 = 501/509 × 100 = 98.4283, approximately 98.43; 509 women exceed 501 men.

- `阿登施泰特 [1]`: 總面積 18.67 平方公里 ， 總人口1010人 ， 其中男性501人 ， 女性509人 （ 2011年12月31日 ） ， 人口密度54人 / 平方公里 。

### ID 6921

冠蕉鵑和鸚鵡是唯一含有大量綠色色素的鳥類。

Sub4: **supports**; sub6: **supports**; reasoned label: **refutes**.

The source explicitly says parrots are green due to structural coloration, NOT green pigment. The claim incorrectly groups parrots with the pigment-bearing bird. All six submissions agree on the wrong supports label.

- `冠蕉鵑 [2]`: 冠蕉鵑是唯一現存的鳥類含有大量綠色色素的 ， 雖然鸚鵡也呈綠色 ， 但這些並非色素 ， 而是結構生色的 。

### ID 8668

總部位於中國上海的中芯國際是集成電路晶圓代工企業之一，也是中國規模最大的集成電路芯片製造產品 。

Sub4: **supports**; sub6: **supports**; reasoned label: **refutes**.

The supplied text identifies SMIC as a manufacturing enterprise, while the claim calls that same entity a manufactured product. All six label supports despite the enterprise/product substitution.

- `中芯國際 [50]`: SH ） ） 於2000年4月3日在開曼群島註冊成立 ， 總部位於中國大陸上海 。
- `中芯國際 [52]`: 是世界領先的集成電路晶圓代工企業之一 ， 也是中國大陸規模最大 、 技術最先進的集成電路芯片製造企業 。

### ID 18458

1980年出生的容祖兒是女歌手及演員，獲得唯一一次《勁歌金曲頒獎典禮》最受歡迎女歌星。

Sub4: **NOT ENOUGH INFO**; sub6: **NOT ENOUGH INFO**; reasoned label: **refutes**.

The source says twelve wins of this award; the claim says exactly one. The other true biographical details do not resolve that contradiction.

- `容祖兒 [0]`: 容祖兒 （ Joey Yung Cho - Yee ) ， 香港女歌手及演員 ， 出道至今已發行超過30張錄音室專輯 ， 曾10度在香港紅磡體育館開唱 ， 舉辦逾150場世界巡迴演唱會 ， 爲香港樂壇多項獎項紀錄保持者 ， 共十二次獲得 《 勁歌金曲頒獎典禮 》 最受歡迎女歌星 ， 十一次獲得 《 叱吒樂壇流行榜頒獎典禮 》 女歌手金獎 ， 連續十四年獲得 《 十大中文金曲頒獎頒獎典禮 》 最優秀流行女歌手大獎 ， 三次獲得四臺聯頒傳媒大獎 ， 並於2010至2014年間五度打入福布斯中國名人榜 ， 被香港電臺形容爲 「 在粵語歌壇擁有無可動搖的地位 」 。

### ID 30161

咸豐帝駕崩後，在太廟奉祀的追尊名號爲文宗，諡號簡稱爲顯皇帝，長眠於清東陵中的定陵。

Sub4: **NOT ENOUGH INFO**; sub6: **NOT ENOUGH INFO**; reasoned label: **supports**.

The source gives temple name Wenzong, shortened posthumous name Xian Emperor, and burial in Dingling of the Eastern Qing Tombs. 長眠於 paraphrases 葬於.

- `咸豐帝 [3]`: 死後廟號文宗 （ -LSB- ᠸᡝᠨᡯᡠᠩ , v = wendzung -RSB- ） ， 諡號簡稱爲顯皇帝 （ -LSB- ᡳᠯᡝᡨᡠ ᡥᡡᠸᠠᠩᡩᡳ , v = iletu hūwangdi -RSB- ） ， 葬於清東陵中的定陵 。

### ID 13818

大龍湫是中國貧富差距最大的城市，落差高達192公尺。

Sub4: **NOT ENOUGH INFO**; sub6: **NOT ENOUGH INFO**; reasoned label: **refutes**.

Dalongqiu is a waterfall with a 192-metre drop, not a city with the largest wealth gap. Shared numerical text masks an entity/type change.

- `大龍湫 [0]`: 大龍湫 （ - { zh - cn : ; zh - hk : ; zh - tw : } - ） ， 是中國 “ 四大名瀑 ” 之一 ， 又名 “ 大瀑布 ” ， 位於浙江省溫州市雁蕩山風景區內 ， 爲 “ 雁蕩三絕 ” 之一 。
- `大龍湫 [2]`: 瀑布落差192米 ， 是中國落差最大的瀑布 。

### ID 31101

加拿大在1931年成爲獨立國家，但元首仍是當時的英國女王。

Sub4: **supports**; sub6: **supports**; reasoned label: **refutes**.

For the 1931 independence event the source explicitly names King George V. The claim instead says the contemporary British queen.

- `加拿大 [14]`: 1931年12月11日 ， 英國通過威斯敏斯特法令 ， 令加拿大成爲獨立國家 ， 但國家元首依舊是當時的英國國王喬治五世 ， 且英國國會依舊掌握有加拿大的修憲權 。

### ID 20964

獨家保鑣是一部電視節目，由金牌風華影像製作公司製作。

Sub4: **refutes**; sub6: **refutes**; reasoned label: **supports**.

The work is produced by the named company and broadcast on television channels; 電視節目 is a broader compatible description, not a conflicting medium.

- `獨家保鑣 [1]`: 由金牌風華影像製作公司製作 。
- `獨家保鑣 [3]`: 2016年9月21日開鏡 ， 三立都會臺於10月26日晚上8點首播 ， 東森綜合臺則於當天晚上9點播出 。

### ID 24627

獨家保鑣的演員是謝佳見，是由影視公司製作。

Sub4: **NOT ENOUGH INFO**; sub6: **NOT ENOUGH INFO**; reasoned label: **supports**.

The source explicitly gives Xie Jia-jian as a lead actor and the audiovisual production company; the generic production-company description is supported.

- `獨家保鑣 [1]`: 由金牌風華影像製作公司製作 。
- `獨家保鑣 [2]`: 由謝佳見 、 洪小鈴 、 黃薇渟 、 孫沁嶽領銜主演 。

### ID 12108

士林第一座天主教堂爲聖母無原罪主教座堂。

Sub4: **NOT ENOUGH INFO**; sub6: **NOT ENOUGH INFO**; reasoned label: **refutes**.

The identified cathedral is in Datong District, not Shilin. Its designation as Taipei’s first Catholic church does not support Shilin’s first church.

- `聖母無原罪主教座堂_(臺灣) [0]`: 聖母無原罪主教座堂位於臺灣台北市大同區 ， 爲天主教臺北總教區的主教座堂 ， 也是臺北市首座天主教堂 ； 由於座落於民生西路 ， 亦名民生西路天主堂 。

## What the flags suggest

- Numerals often match while the relation or quantifier changes: twelve wins versus exactly one; king versus queen; waterfall height versus a city’s inequality.
- Both final candidates can miss straightforward supports paraphrases and call them NEI. This does not mean all NEI predictions should be shifted toward supports.
- Shared true clauses can mask one false clause; the full claim needs verification.
- Later submissions sometimes fix shared final-candidate errors, but also introduce different errors. The reviewed set is biased and cannot justify switching final selections on its counts alone.
- The earlier unanimous mistakes (IDs6921 and8668) show why model agreement is not proof of correctness.

## Measured dev errors versus inferred test errors

Actual dev mistakes have gold labels. The existing all-claim analysis gives sub6 refutes recall71.7%, with190 refutes→NEI and132 NEI→refutes errors; sub8 has196 refutes→NEI. Use these measured errors for training/validation design. Treat the test judgments here only as qualitative hypotheses about failure patterns.

For every reviewed case and every later submission, filter `possible_test_errors.csv`. Full source text is preserved in `judgments.json`. `summary.json` records scope and shared flags. Older judgments are carried forward with their original confidence; they remain provisional rather than becoming ground truth through repetition.
