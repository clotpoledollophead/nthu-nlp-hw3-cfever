# Manual test-prediction review — 2026-11-07

Compared all 6000 rows across submissions 1–6: 1215 claims have at least one label disagreement; 275 differ between submissions 4 and 6. Screened the 4-vs-6 disagreement dossiers and additionally inspected 69 unanimous-supports claims containing negation, quantifiers, or comparison words. This is a targeted review, not an exhaustive manual labeling of 6000 claims.

Judgments below are my reasoning from the supplied Wikipedia snapshot, not hidden Kaggle answers. A different label is a likely error, not a confirmed leaderboard mistake. Evidence IDs are local wiki sentence coordinates; test annotations and accepted evidence groups are unavailable. No submission CSV was edited.

Recorded 61 reasoned cases: 58 high-confidence and 3 medium-confidence. These counts describe the reviewed subset and cannot estimate or rank full submission accuracy.

| Submission | High-confidence likely label errors identified in this subset |
|---|---:|
| 1 | 32 |
| 2 | 25 |
| 3 | 27 |
| 4 | 28 |
| 5 | 30 |
| 6 | 41 |

## Main findings

- Models often accept the true parts of a compound claim and ignore the altered school, date, relation, or measurement unit.
- Genuine supports are frequently labeled NEI even when a sentence directly states the fact.
- Numeric reasoning includes unit dimensions, ROC/Gregorian conversion, year differences, and ratios—not just digit matching.
- Multi-page joins and infobox fields cause errors. The Collins cases show that the correct article may contain the needed fact even when the selected evidence comes from similarly named places.
- Unanimity is not a correctness guarantee: IDs 6921 (parrot pigment) and 8668 (enterprise versus product) are likely wrong in all six submissions.
- Unsupported detail must be distinguished from explicit contradiction: illness does not refute cancer, and a science degree does not establish a physics degree.

## Individual findings

### ID 9660 — high confidence

中國皇帝的稱號是由三皇之一的神農創立的。

**My label:** refutes. **Likely wrong submissions:** 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / N / R / N / N.

The title 皇帝 is explicitly credited to Qin Shi Huang in 221 BCE, not Shennong.

- `中國皇帝 [1]`: 皇帝稱號則始創於公元前221年的秦朝 ， 秦始皇以自己一統海內的功績爲傲 ， 認爲自己德高 「 三皇 」 、 功蓋 「 五帝 」 ， 古往今來的統治者無人能及 ， 最好用新的稱號來標誌自己的尊貴身份 ， 於是創號 “ 皇帝 ” ， 自己稱 “ 始皇帝 ” ， 規定後世稱 “ 二世皇帝 ” 、 “ 三世皇帝 ” ， 乃至千秋萬世 。

### ID 7874 — high confidence

屬於上海鐵路局的新槐站尚未興建完成，其鐵路車站等級爲四等站。

**My label:** refutes. **Likely wrong submissions:** 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / N / R / R / S.

The station was built in 1960 and subsequently abandoned. Matching the railway bureau and class does not support the added claim that construction is unfinished.

- `新槐站 [1]`: 車站建於1960年 ， 有長牛鐵路經過該站 ， 現已廢棄 ， 車站及其上下行區間均未電氣化 。
- `新槐站 [2]`: 車站距離長興站29公里 ， 隸屬上海鐵路局 ， 是四等站 。

### ID 29427 — high confidence

於1939年6月設立的臺中州立林業試驗場在臺中州能高郡設有埔里分場。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 4, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / N / R / N / S / R.

The forestry station was established in June 1939 and had a Puli branch; Puli Street belonged to Nenggao District. The district is inferred by joining two source sentences.

- `臺中州立林業試驗場 [0]`: 臺中州立林業試驗場爲臺灣日治時期臺中州的林業試驗機構 ， 設立於1939年6月 ， 本場位於臺中州廳構內 ， 並在埔里街大肚城設有埔里分場 。
- `埔里街 [0]`: 埔里街 ， 爲1920年 ~ 1945年間存在之行政區 ， 轄屬臺中州能高郡 ， 爲能高郡役所所在地 。

### ID 26152 — high confidence

彼得·柴可夫斯基出生在沃特金斯克，於二十二歲時進入茱莉雅音樂學院。

**My label:** refutes. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / R / N.

At age 22 he entered Saint Petersburg Conservatory, not Juilliard. The correct birthplace does not rescue the incorrect school.

- `彼得·柴可夫斯基 [4]`: 柴可夫斯基出生於沃特金斯克一個貴族家庭 ， 從小在母親的教導下學習鋼琴 ， 由於父親的反對 ， 進入法學院學習 ， 畢業以後在法院工作 。
- `彼得·柴可夫斯基 [5]`: 二十二歲時柴可夫斯基辭職 ， 進入聖彼得堡音樂學院 ， 跟隨安東 · 魯賓斯坦學習音樂創作 ， 成績優異 。

### ID 26156 — high confidence

彼得·柴可夫斯基出生在沃特金斯克，於二十二歲時進入茱莉雅音樂學院。

**My label:** refutes. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / R / N.

Same school substitution as ID 26152: Saint Petersburg Conservatory, not Juilliard.

- `彼得·柴可夫斯基 [4]`: 柴可夫斯基出生於沃特金斯克一個貴族家庭 ， 從小在母親的教導下學習鋼琴 ， 由於父親的反對 ， 進入法學院學習 ， 畢業以後在法院工作 。
- `彼得·柴可夫斯基 [5]`: 二十二歲時柴可夫斯基辭職 ， 進入聖彼得堡音樂學院 ， 跟隨安東 · 魯賓斯坦學習音樂創作 ， 成績優異 。

### ID 3386 — high confidence

無產階級文化大革命在1966年時發生，秦腔因此式微。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 4, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / S / N.

The source explicitly says the 1966 Cultural Revolution severely damaged Qinqiang; 式微 is a reasonable paraphrase of this decline.

- `秦腔 [3]`: 1966年無產階級文化大革命時 ， 全國的戲曲社廣受批鬥 ， 秦腔大受打擊 ， 如今殘存於陝西 、 甘肅 、 青海 、 寧夏 、 新疆的老年人口 。
- `文化大革命 [0]`: 無產階級文化大革命 ， 通稱文化大革命 、 簡稱文革 ， 是中華人民共和國曆史上的一場全國性政治運動 ， 於1966年5月16日 － 1976年10月6日間發生在中國大陸境內 。

### ID 3382 — high confidence

由於1966年的無產階級文化大革命，使得秦腔式微。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / N / N.

The source directly links the 1966 Cultural Revolution to severe harm and decline of Qinqiang.

- `秦腔 [3]`: 1966年無產階級文化大革命時 ， 全國的戲曲社廣受批鬥 ， 秦腔大受打擊 ， 如今殘存於陝西 、 甘肅 、 青海 、 寧夏 、 新疆的老年人口 。

### ID 17330 — high confidence

二二八事件中，有許多未參與的臺灣菁英，在同一時段遭到迫害。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / R / R / R / N.

The source explicitly includes elites unconnected to the protests among those arrested, executed, or disappeared.

- `二二八事件 [23]`: 二二八事件導致大量臺灣籍居民遭到逮捕 、 槍斃或失蹤 ， 包括無關抗爭的菁英人士 。

### ID 6753 — high confidence

伊阿珀託斯有4個兒子，其中一位爲普羅米修斯。

**My label:** supports. **Likely wrong submissions:** 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / N / S / N / S / S.

The source lists four children including Prometheus and separately identifies the family relationship. This is not an unknown relation.

- `伊阿珀託斯 [5]`: 總之他與妻子生了4位第二代泰坦神 ： 普羅米修斯 、 厄庇墨透斯 、 墨諾提俄斯和阿特拉斯 。
- `厄庇墨透斯 [3]`: 厄庇墨透斯是第一代提坦神伊阿珀託斯的兒子 ， 普羅米修斯 （ 即 “ 先見之明 ” ） 的兄弟 。
- `普羅米修斯 [1]`: 他是大地之母蓋亞與烏拉諾斯的女兒忒彌斯與伊阿珀託斯的兒子 。

### ID 7728 — high confidence

釣魚臺列嶼位於東海南部，總陸地面積 6.1636 － 7平方公里，其各島泥土很厚 、 風浪比較小 ， 只有釣魚臺上有淡水溪流。

**My label:** refutes. **Likely wrong submissions:** 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / R / S / R / R.

The claim says thick soil and small waves; the source explicitly says soil is not thick and waves are large.

- `釣魚臺列嶼 [0]`: 釣魚臺列嶼是位於東海南部 、 臺灣與八重山群島以北 、 沖繩海槽南端西北方向的一組島嶼 ， 由釣魚臺 、 黃尾嶼 、 赤尾嶼 、 南小島 、 北小島等島嶼及岩礁構成 ， 總陸地面積 6.1636 － 7平方公里 ， 其中主島釣魚臺之面積 3.82 － 4.38 平方公里 （ 潮差變化 ） ， 高363公尺 。
- `釣魚臺列嶼 [1]`: 各島泥土不厚 、 風浪較大 ， 僅釣魚臺上有淡水溪流 。

### ID 10279 — high confidence

使用穀物來製作的加拿大威士忌，其產地遍及全球。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / N / R / N / N / R.

The source says manufactured only in Canada. Made from grain is correct, but worldwide production directly conflicts with only-in-Canada.

- `加拿大威士忌 [0]`: 加拿大威士忌 （ Canadian Whisky ） ， 是一種只在加拿大製造的清淡威士忌 。
- `加拿大威士忌 [3]`: 原料上 ， 雖然加拿大威士忌常常被認爲是一種用裸麥 （ 黑麥 ） 製造的威士忌 ， 但實際上加拿大威士忌是不折不扣的穀物威士忌 — — 使用包括玉米 、 裸麥 、 裸麥芽與大麥芽等多種的穀物材料來製作 。

### ID 31052 — high confidence

一千多年前加拿大杳無人煙。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / N / R / N / R / R.

The supplied corpus describes Indigenous inhabitants 1400 years ago and settlement much earlier, contradicting the claim of no inhabitants over a thousand years ago.

- `加拿大 [8]`: 加拿大在1400年前即有原住民在此生活 。
- `加拿大歷史 [1]`: 當地的原住民由印第安人和因紐特人組成 ， 大約在 33,000 年前移居到北美洲 。

### ID 8655 — high confidence

位於臺北市中正區的臺北市客家文化主題公園隔壁正是於2008年開館的臺北市兒童交通博物館。

**My label:** refutes. **Likely wrong submissions:** 1, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / R / R / R / N.

The museum closed in 2008 and its former site became the park; the claim instead says a museum opened in 2008 next door.

- `臺北市客家文化主題公園 [0]`: 臺北市客家文化主題公園 ， 是一所位於臺北市中正區的主題公園 ， 佔地約4公頃 。
- `臺北市客家文化主題公園 [1]`: 前身爲臺北市兒童交通博物館 ， 於2008年9月17日閉館 ， 原址移交臺北市政府客家事務委員會 ， 經翻修後2011年10月15日正式開園 。

### ID 11739 — high confidence

普羅米修斯的繼父伊阿珀託斯可以視爲人類始祖。

**My label:** refutes. **Likely wrong submissions:** 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / N / R / R.

Iapetus is identified as Prometheus’s father, not stepfather. The human-ancestor portion is separately supported.

- `普羅米修斯 [1]`: 他是大地之母蓋亞與烏拉諾斯的女兒忒彌斯與伊阿珀託斯的兒子 。
- `伊阿珀託斯 [6]`: 因此他可被看作是人類的始祖 （ 在希臘神話中 ， 人類是由普羅米修斯製造出來的 ） 。

### ID 27286 — high confidence

有機化合物四碘化二磷在有機化學中會氧化。

**My label:** refutes. **Likely wrong submissions:** 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / N / R / N / R / R.

The claim calls P2I4 an organic compound; the source explicitly calls it inorganic. This is sufficient to refute the compound claim without judging the oxidation clause.

- `四碘化二磷 [0]`: 四碘化二磷是一種無機化合物 ， 化學式爲P2I4 。

### ID 20400 — high confidence

位於臺北市信義區的永春高級中學學生人數超過千人。

**My label:** supports. **Likely wrong submissions:** 1, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / S / S / N / N / S.

The school is in Xinyi District and has about 1650 students; 1650 is greater than 1000.

- `臺北市立永春高級中學 [45]`: | students = 約1650人
- `臺北市立永春高級中學 [65]`: | address = 臺北市信義區松山路654號

### ID 20401 — high confidence

位於臺北市信義區松山路的永春高級中學學生人數約1650人。

**My label:** supports. **Likely wrong submissions:** 1, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / S / S / N / S / S.

The address is Songshan Road in Xinyi District and the student count is approximately 1650, exactly matching the claim.

- `臺北市立永春高級中學 [45]`: | students = 約1650人
- `臺北市立永春高級中學 [65]`: | address = 臺北市信義區松山路654號

### ID 21732 — high confidence

創立於2010年且運營國內和去其他中東地區國家和歐洲的國際航班的ATA航空是伊朗航空公司。

**My label:** supports. **Likely wrong submissions:** 2, 3, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / N / N / N / N / S.

The local source supplies the 2010 founding date, Iranian identity, and domestic/Middle-East/European services.

- `ATA航空_(伊朗) [18]`: | founded = 2010年
- `ATA航空_(伊朗) [27]`: ATA航空 ( IATA代碼 ： I3 ； ICAO代碼 ： TBZ ， 呼號 ： ATALAR ） 是一家樞紐機場設在大不里士的的伊朗航空公司 。
- `ATA航空_(伊朗) [28]`: ATA航空運營國內和去其他中東地區國家和歐洲的國際航班 。

### ID 11288 — high confidence

有兩根弦的二胡屬於管樂器，通常以木材製作。

**My label:** refutes. **Likely wrong submissions:** 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / N / R / R.

Erhu is a bowed string instrument, not a wind instrument. Two strings and wooden construction do not make the whole claim true.

- `二胡 [0]`: 二胡 ， 古稱胡琴 、 奚琴 ， 於中華民國時期改稱二胡 ， 是一種拉絃樂器 。
- `二胡 [1]`: 有兩根弦 ， 現代二胡以純五度定弦 ， 在胡琴之中屬於中高音域樂器 。
- `二胡 [6]`: 制琴師通常以木材製作二胡 ， 如紅木 、 小葉紫檀 、 烏木 、 雞翅木 、 血檀 、 大葉紫檀 、 非洲紅花梨 、 非洲紫檀等 ， 也有制琴師以象牙 、 玉石 、 塑膠等材料製作二胡 ， 因爲他們有聲學以外的考量 。

### ID 10053 — high confidence

世界狂犬病日定於狂犬病疫苗發明者過世的日子。

**My label:** supports. **Likely wrong submissions:** 1, 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / S / R / S / S.

The source expressly links September 28 to the death date of the first rabies-vaccine inventor.

- `世界狂犬病日 [0]`: 世界狂犬病日 （ 英語 ： World Rabies Day ） ， 是聯合國所指定的紀念日 ， 定於每年的9月28日 。
- `世界狂犬病日 [2]`: 日期選在9月28日 ， 是爲了紀念是第一個發明狂犬病疫苗的路易 · 巴斯德 （ 逝於1895年9月28日 ） 。

### ID 26593 — high confidence

1455年漢南君被流放，四年後生病去世，享年30。

**My label:** supports. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / S / S / S / R.

Exiled in 1455 and died ill in 1459 aged thirty. 1459 minus 1455 equals four.

- `漢南君 [1]`: 1455年6月11日 （ 世祖三年 ） 遭流放 ， 於1456年6月27日遷至咸陽 。
- `漢南君 [2]`: 1459年5月29日 （ 世祖五年 ） 病逝 ， 年三十 。

### ID 9403 — high confidence

蝶戀花的名字來自梁武帝蕭衍長子所創作的詩句。

**My label:** refutes. **Likely wrong submissions:** 1, 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / R / N / R / S / S.

The poet is Xiao Gang, explicitly the third son of Emperor Wu, whereas the claim calls him the eldest son.

- `蝶戀花 [0]`: 蝶戀花 ， 詞牌名 ， 唐教坊曲名 ， 取自梁簡文帝蕭綱東飛伯勞歌詩句 “ 翻階蛺蝶戀花情 ” 中的三個字 。
- `梁簡文帝 [0]`: 梁簡文帝蕭綱  ， 字世贊 ， 一作世纘 ， 小字六通 ， 梁武帝蕭衍第三子 ， 昭明太子蕭統的胞弟 ， 母丁令光 。

### ID 9305 — high confidence

聯合國祕書處的長官是聯合國祕書長，一般尊稱閣下。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / R / N.

The Secretary-General heads the Secretariat; the style field explicitly supplies 閣下.

- `聯合國祕書處 [2]`: 祕書處的首長是聯合國祕書長 ， 由大會任命 ， 一般也被視爲聯合國的行政首長 。
- `聯合國祕書長 [18]`: | style = 閣下

### ID 28433 — high confidence

位於南投縣水里鄉的南投縣私立三育高級中學是屬於基督復臨安息日會的學校，於2001年創辦且學校學生人數有160人。

**My label:** refutes. **Likely wrong submissions:** 1, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / R / R / N / N.

The school is in Yuchi Township, not Shuili Township. This explicit mismatch refutes the claim regardless of its founding-date clause.

- `南投縣私立三育高級中學 [54]`: 南投縣私立三育高級中學 ( 字面意義 「 臺灣復臨書院 」 ） ， 簡稱三育高中 ， 是一所位於南投縣魚池鄉正式立案的私立完全中學 。

### ID 5068 — high confidence

懂得冰島語的人不代表能看懂冰島的古代文學作品 。

**My label:** refutes. **Likely wrong submissions:** 1, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / R / R / R / R / S.

The source explicitly says Icelandic speakers can readily read and understand the old literature; the claim denies that implication.

- `冰島語 [5]`: 所以 ， 現代冰島人或懂得冰島語的人不須花太多時間即能方便地閱讀及能理解維京時代的古代文學作品或冰島的古代文學作品 。

### ID 27828 — high confidence

梁詠琪在民國93年推出華語音樂專輯《歸屬感》。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / N / S / N / R.

ROC year 93 is 2004 (93 + 1911); the source dates this Mandarin-language album to April 23, 2004.

- `歸屬感_(專輯) [0]`: 《 歸屬感 》 是梁詠琪的國語音樂專輯 ， 於2004年4月23日推出 ， 共推出了香港版及臺灣精裝版 。

### ID 11738 — high confidence

普羅米修斯的父親伊阿珀託斯可以視爲人類後代。

**My label:** refutes. **Likely wrong submissions:** 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / S / S / N / N.

The source describes Iapetus as a human ancestor, not a descendant.

- `普羅米修斯 [1]`: 他是大地之母蓋亞與烏拉諾斯的女兒忒彌斯與伊阿珀託斯的兒子 。
- `伊阿珀託斯 [6]`: 因此他可被看作是人類的始祖 （ 在希臘神話中 ， 人類是由普羅米修斯製造出來的 ） 。

### ID 10541 — high confidence

因山形酷似大象而得名的象山位於臺北市信義區。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / N / N / S / N / N.

One sentence explicitly supplies both Xinyi District and naming after the elephant-like mountain shape.

- `象山_(臺北市) [0]`: 象山位於臺北市信義區 ， 位於臺北盆地東緣的南港山系西側 ， 因山形似象而得名 ， 與鄰近的獅山 、 虎山 、 豹山合稱爲四獸山 。

### ID 30044 — high confidence

臺灣省的其中一個定義是，中華人民共和國未實際統治，但宣稱擁有主權的領土境內劃分單位。

**My label:** supports. **Likely wrong submissions:** 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / S / S / N / N.

The claim explicitly asks for one definition; the disambiguation entry supplies the claimed-but-not-administered PRC provincial unit.

- `臺灣省_(消歧義) [7]`: 臺灣省 ， 中華人民共和國宣稱擁有主權 ， 而未實際統治的一級行政區 。

### ID 22981 — high confidence

駐瑞士臺北文化經濟代表團負責推動雙邊關係與提供臺胞急難救助服務。

**My label:** supports. **Likely wrong submissions:** 1, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / S / S / R / R.

The source expressly lists promoting bilateral relations and emergency assistance for nationals abroad.

- `駐瑞士臺北文化經濟代表團 [34]`: 代表團負責推動臺灣與瑞士之間的雙邊關係 ， 以及辦理護照 、 簽證 、 等領事相關業務 ， 並提供僑民服務與旅外國人急難救助 ， 功能等同邦交國的大使館 。

### ID 30073 — high confidence

西班牙河流胡卡爾河所在地是伊比利半島，每秒有49.22平方公尺水量流過。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / S / N / R / R / S.

The source gives 49.22 cubic metres per second. The claim changes the unit to square metres; area and volume are not interchangeable.

- `胡卡爾河 [0]`: 胡卡爾河 （ 西班牙語 ： Río Júcar ） 是西班牙的河流 ， 位於伊比利亞半島 ， 流經昆卡省 、 阿爾瓦塞特省和華倫西亞 ， 河道全長 497.5 公里 ， 流域面積 21,579 平方公里 ， 平均流量每秒 49.22 立方米 。

### ID 30074 — high confidence

西班牙河流胡卡爾河所在地是伊比利半島，每秒有近50平方公尺水量流過。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / S / N / S / S / N.

Rounding 49.22 to nearly 50 does not fix the wrong square-metre unit; the source uses cubic metres per second.

- `胡卡爾河 [0]`: 胡卡爾河 （ 西班牙語 ： Río Júcar ） 是西班牙的河流 ， 位於伊比利亞半島 ， 流經昆卡省 、 阿爾瓦塞特省和華倫西亞 ， 河道全長 497.5 公里 ， 流域面積 21,579 平方公里 ， 平均流量每秒 49.22 立方米 。

### ID 30078 — high confidence

西班牙河流胡卡爾河所在地是伊比利半島西側，每秒有49.22平方公尺水量流過。

**My label:** refutes. **Likely wrong submissions:** 1, 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / N / R / R / S.

Regardless of the extra west-side detail, square metres per second does not match the supplied volumetric discharge in cubic metres per second.

- `胡卡爾河 [0]`: 胡卡爾河 （ 西班牙語 ： Río Júcar ） 是西班牙的河流 ， 位於伊比利亞半島 ， 流經昆卡省 、 阿爾瓦塞特省和華倫西亞 ， 河道全長 497.5 公里 ， 流域面積 21,579 平方公里 ， 平均流量每秒 49.22 立方米 。

### ID 30077 — high confidence

胡卡爾河所在地是伊比利半島，爲西班牙的河流，每秒有492200平方公分水量流過。

**My label:** refutes. **Likely wrong submissions:** 1, 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / N / R / R / N.

492200 square centimetres is not a unit conversion of 49.22 cubic metres: it changes dimensionality.

- `胡卡爾河 [0]`: 胡卡爾河 （ 西班牙語 ： Río Júcar ） 是西班牙的河流 ， 位於伊比利亞半島 ， 流經昆卡省 、 阿爾瓦塞特省和華倫西亞 ， 河道全長 497.5 公里 ， 流域面積 21,579 平方公里 ， 平均流量每秒 49.22 立方米 。

### ID 16790 — high confidence

上呼吸道感染病徵跟治療方法都和流行性感冒近似。

**My label:** refutes. **Likely wrong submissions:** 1, 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / R / S / R / S / S.

The source says symptoms are similar BUT treatments differ. The claim incorrectly makes both similar.

- `上呼吸道感染 [7]`: 流行性感冒的病徵與上呼吸道感染近似 ， 但是治療方法不同 ， 所以要把兩者好好區分 。

### ID 30574 — high confidence

海拔高度不足三千的茨沃爾弗科費爾山於1874年前已被人類登頂。

**My label:** refutes. **Likely wrong submissions:** 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / S / R / R.

The source gives 3094 m and first ascent on September 28, 1874, contradicting both under 3000 m and an ascent before 1874.

- `茨沃爾弗科費爾山 [0]`: 茨沃爾弗科費爾山  ， 是意大利的山峯 ， 位於該國東北部 ， 處於博爾扎諾 - 南蒂羅爾自治省和貝盧諾省接壤的邊界 ， 海拔高度 3,094 米 ， 人類在1874年9月28日首次登頂 。

### ID 3463 — high confidence

在河北輕工業管理學校獨立出燕山大學後，2014年工信部、教育部和河北省共建燕山大學。

**My label:** refutes. **Likely wrong submissions:** 1, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / R / R / R / S / S.

The management school merged INTO Yanshan University in 2000, not split out of it. The 2014 joint-development clause is supported but does not fix that reversal.

- `燕山大學 [59]`: 2000年 ， 河北輕工業管理學校併入燕山大學 。
- `燕山大學 [62]`: 2014年 ， 工信部 、 教育部和河北省共建燕山大學 。

### ID 9069 — high confidence

中國古代以爲犀渠爲喫人怪物，後來以犀牛皮做成的名牌也叫做犀渠。

**My label:** refutes. **Likely wrong submissions:** 1, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / R / R / N / S / S.

The later object is a rhinoceros-hide shield (盾牌), not a nameplate (名牌).

- `犀渠 [5]`: 可見犀渠應是古代中國對犀牛的誤解 ， 錯認其爲食人怪物 。
- `犀渠 [6]`: 後來用犀皮製成的盾牌 ， 也稱作犀渠 。

### ID 27074 — high confidence

法西斯主義的創始人是貝尼託·墨索里尼，被維多·伊曼紐三世解職後一生都被軟禁在一間別墅裏。

**My label:** refutes. **Likely wrong submissions:** 1, 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / N / R / N / N.

The source says he was rescued from confinement and subsequently headed another government; this contradicts confinement in one villa for the rest of his life.

- `貝尼託·墨索里尼 [1]`: 墨索里尼於1925年獲得總理身份 ， 而且以 「 元首 」 的稱號鞏固了自己的權臣地位 ， 並自同年一直至1943年7月25日期間於義大利實施獨裁統治 ， 1938年3月30日亦獲得了意大利最高軍銜 「 最高帝國元帥 」 ， 墨索里尼後於1943年7月失勢下野 ， 被意大利新政府拘捕 ， 但旋即被德軍特種部隊救出 ， 改任德國的傀儡國意大利社會共和國的政府總理 。
- `貝尼託·墨索里尼 [24]`: 同年9月12日德國發動橡樹行動 ， 成功營救出被軟禁的墨索里尼 。

### ID 26703 — high confidence

《 臺灣周遊唱歌 》在2000年發行，此曲由宇井英作詞 。

**My label:** refutes. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / R / N.

The source dates publication to February 20, 1910, not 2000.

- `臺灣周遊唱歌 [0]`: 《 臺灣周遊唱歌 》 發行於明治43年 （ 1910年 ） 2月20日 ， 爲日治時期臺灣總督府於臺灣實施歌唱教育的教材 。
- `臺灣周遊唱歌 [1]`: 該曲由宇井英作詞 ， 高橋二三四作曲 ， 歌詞以和歌的七五調寫成 ， 共有90節 ， 介紹臺灣地名產物 、 舊剎古廟 、 名勝史蹟 、 史話等 。

### ID 24665 — medium confidence

臺北鐵路地下化專案所有的工程覈定經費是一千七百四十一億新臺幣。

**My label:** supports. **Likely wrong submissions:** 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / N / S / S / N.

The amount 一千七百四十一億 matches 1,741 億. The source says total project expenditure; the extra 核定 wording is not separately established here.

- `臺北鐵路地下化專案 [2]`: 總工程經費爲新臺幣 1,741 億元 。

### ID 24625 — high confidence

獨家保鑣的演員是謝佳見，是由金牌風華影像製作公司製作。

**My label:** supports. **Likely wrong submissions:** 3, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / N / N / N / S.

Both the production company and Xie Jia-jian’s starring role are explicitly supplied.

- `獨家保鑣 [1]`: 由金牌風華影像製作公司製作 。
- `獨家保鑣 [2]`: 由謝佳見 、 洪小鈴 、 黃薇渟 、 孫沁嶽領銜主演 。

### ID 19217 — high confidence

臺中清泉崗機場於冷戰時期提供美國軍方重要支援。

**My label:** supports. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / S / S / S / N.

The source calls it a major US Far East air base during the Cold War and a dedicated ROC/US military airport, supporting the claim of important support for the US military.

- `臺中清泉崗機場 [49]`: 該機場於日治時期開闢 ， 在冷戰時期由美軍協助擴建至今日規模 ， 當時爲美軍在遠東地區第二大空軍基地 ， 僅次於克拉克空軍基地 。
- `臺中清泉崗機場 [50]`: 清泉崗曾是中華民國空軍和駐臺美軍專用的軍用機場 ， 之後因應臺中水湳機場的關閉而轉型爲 。

### ID 4676 — high confidence

于化虎這名歷史人物曾未被引用到任何影視作品中。

**My label:** refutes. **Likely wrong submissions:** 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / N / R / R / N.

The film protagonist is explicitly based on Yu Huahu, refuting the claim that no screen work ever used him.

- `于化虎 [8]`: 電影 《 地雷戰 》 的主人公趙虎 ， 主要就是根據于化虎和另一位爆炸大王趙守福的事蹟創作的 。

### ID 23179 — high confidence

中華人民共和國政治運動的受難者張志新被監禁六年後被執行死刑。

**My label:** supports. **Likely wrong submissions:** 1, 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / N / S / S / N.

The supplied source explicitly states six years of imprisonment, 1969–1975, ending in execution.

- `張志新 [2]`: 她的監禁生涯從1969年到1975年一共持續了六年 ， 直至被執行死刑 。

### ID 29103 — high confidence

阿登施泰特的性別比約爲98.43，女性人數較多。

**My label:** supports. **Likely wrong submissions:** 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / R / N / N / N / R.

Male/female × 100 = 501/509 × 100 = 98.4283, approximately 98.43; 509 women exceed 501 men.

- `阿登施泰特 [1]`: 總面積 18.67 平方公里 ， 總人口1010人 ， 其中男性501人 ， 女性509人 （ 2011年12月31日 ） ， 人口密度54人 / 平方公里 。

### ID 30159 — high confidence

咸豐帝駕崩後，在太廟奉祀的追尊名號爲文宗，諡號簡稱爲顯皇帝，葬於清東陵中的昌陵。

**My label:** refutes. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / R / N.

The burial is in Dingling (定陵), not Changling (昌陵). The matching temple name and posthumous name do not rescue the wrong tomb.

- `咸豐帝 [3]`: 死後廟號文宗 （ -LSB- ᠸᡝᠨᡯᡠᠩ , v = wendzung -RSB- ） ， 諡號簡稱爲顯皇帝 （ -LSB- ᡳᠯᡝᡨᡠ ᡥᡡᠸᠠᠩᡩᡳ , v = iletu hūwangdi -RSB- ） ， 葬於清東陵中的定陵 。

### ID 7357 — high confidence

至今恐龍總目中屬名最短的是敏迷龍屬。

**My label:** refutes. **Likely wrong submissions:** 3, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / N / R / R / N.

The source says Minmi formerly held the shortest-name record and lists shorter later names; the claim incorrectly says it still holds it.

- `敏迷龍屬 [7]`: 敏迷龍曾擁有恐龍中最短的屬名 ， 之後由2004年發現於中國的肉食性恐龍寐龍 （ Mei ） 、 以及在2009年發現於蒙古國的足龍 （ Kol ） 、 2015年發表的奇翼龍 ( Yi ) 。

### ID 8824 — high confidence

1965年的方言電影《地獄新娘》導演是辛奇。

**My label:** supports. **Likely wrong submissions:** 1, 2, 3, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / N / N / S / R / R.

The source explicitly identifies the 1965 Taiwanese-language film and director Xin Qi. Taiwanese-language film reasonably satisfies the broader dialect-film description.

- `地獄新娘_(1965年電影) [0]`: 是一部1965年的臺語電影 ， 導演辛奇 、 編劇張淵福 、 音樂楊三郎 ， 演員有金玫 、 柯俊雄 、 柳青 、 歐威 、 金塗 、 楊月帆 、 周遊 、 王滿嬌 、 戴佩珊 、 小惠 。

### ID 19457 — high confidence

科林斯位在美國喬治亞州沃克縣， 它的面積和人口皆未知。

**My label:** supports. **Likely wrong submissions:** 1, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / S / S / N / N.

The FULL correct Walker County article supplies both location and unknown area/population. Other Collins pages are distractors, not necessary evidence.

- `科林斯_(喬治亞州沃克縣) [0]`: 科林斯  是位於美國喬治亞州沃克縣的一個非建制地區 。
- `科林斯_(喬治亞州沃克縣) [1]`: 該地的面積和人口皆未知 。

### ID 19461 — high confidence

科林斯位在美國喬治亞州沃克縣， 它的面積和人口皆未知。

**My label:** supports. **Likely wrong submissions:** 1, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / S / S / N / N.

Same claim as ID 19457; the correct article itself explicitly states area and population are unknown.

- `科林斯_(喬治亞州沃克縣) [0]`: 科林斯  是位於美國喬治亞州沃克縣的一個非建制地區 。
- `科林斯_(喬治亞州沃克縣) [1]`: 該地的面積和人口皆未知 。

### ID 11096 — high confidence

奧斯卡王子因爲年齡關係沒有王位繼承權。

**My label:** refutes. **Likely wrong submissions:** 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / N / N.

The source calls him third in succession and explains his lower priority than his sister. Lower priority is not no succession right.

- `奧斯卡王子_(斯科訥公爵) [0]`: 奧斯卡 · 卡爾 · 奧洛夫  ， 是一位瑞典王子 ， 他是維多利亞女王儲和丹尼爾親王的第二個孩子 ， 爲瑞典第三順位的王位繼承人 。
- `奧斯卡王子_(斯科訥公爵) [2]`: 根據瑞典憲法 ， 由於他不是父母的首個孩子 ， 因此王位繼承權順序低於他姊姊艾絲黛拉公主 。

### ID 6921 — high confidence

冠蕉鵑和鸚鵡是唯一含有大量綠色色素的鳥類。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / S / S / S / S.

The source explicitly says parrots are green due to structural coloration, NOT green pigment. The claim incorrectly groups parrots with the pigment-bearing bird. All six submissions agree on the wrong supports label.

- `冠蕉鵑 [2]`: 冠蕉鵑是唯一現存的鳥類含有大量綠色色素的 ， 雖然鸚鵡也呈綠色 ， 但這些並非色素 ， 而是結構生色的 。

### ID 8668 — high confidence

總部位於中國上海的中芯國際是集成電路晶圓代工企業之一，也是中國規模最大的集成電路芯片製造產品 。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 3, 4, 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / S / S / S / S.

The supplied text identifies SMIC as a manufacturing enterprise, while the claim calls that same entity a manufactured product. All six label supports despite the enterprise/product substitution.

- `中芯國際 [50]`: SH ） ） 於2000年4月3日在開曼群島註冊成立 ， 總部位於中國大陸上海 。
- `中芯國際 [52]`: 是世界領先的集成電路晶圓代工企業之一 ， 也是中國大陸規模最大 、 技術最先進的集成電路芯片製造企業 。

### ID 19749 — high confidence

臺中清泉崗機場早在鄭氏治臺時期便已開闢完成。

**My label:** refutes. **Likely wrong submissions:** 5, 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / R / R / R / N / N.

The source places airport opening in the Japanese colonial period (1936), not the much earlier Zheng administration.

- `臺中清泉崗機場 [49]`: 該機場於日治時期開闢 ， 在冷戰時期由美軍協助擴建至今日規模 ， 當時爲美軍在遠東地區第二大空軍基地 ， 僅次於克拉克空軍基地 。
- `臺中清泉崗機場 [32]`: | opened = 1936年 （ 昭和11年 ） （ 臺灣日治時期啓用 ） 1954年 （ 空軍基地啓用 ） 2004年3月5日 （ 民用航空站啓用 ）

### ID 25655 — high confidence

臺南市政府引領的臺南市市民卡在2015年被髮行，目前已有健康資料管理功能。

**My label:** refutes. **Likely wrong submissions:** 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / R / S / R / R.

The source says health-information management is planned for the future. The claim incorrectly says it is already available.

- `臺南市市民卡 [0]`: 臺南市市民卡是臺灣台南市境內發行的一種以智慧卡爲載體 ， 達到多卡合一 、 一卡多用的市民卡 ， 由臺南市政府民政局主導 ， 於2015年4月1日發行 。
- `臺南市市民卡 [2]`: 市民卡基礎載具爲一卡通系統 （ 於一卡通現有功能上做擴充及改良 ） ， 具備小額電子錢包的功能 ， 可於臺灣的公共運輸系統 （ 含公共自行車租借 ） 、 特約商店及本市各公共機關 、 市府管轄之名勝古蹟等地使用 ， 除了一般的小額消費外另外還可以至公共機關繳納規費 、 停車費繳交 、 至市立圖書館作爲借書證 、 學校的學生卡以及紅利積點 、 門禁卡等多項功能 ， 未來預計會再增加健康資料管理功能 。

### ID 21260 — high confidence

屬於高句麗式的石砌陵墓建築的檀君陵位於大韓民國的領土。

**My label:** refutes. **Likely wrong submissions:** 2, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / S / R / S / S / R.

The supplied article places the tomb in the DPRK, not the Republic of Korea.

- `檀君陵 [0]`: 檀君陵  是朝鮮民主主義人民共和國境內的一座高句麗式的石砌陵墓建築 ， 坐落在平壤市江東郡西北大樸山東南側山麓的一個斜坡上 ， 與東北方的阿達山相對而立 。

### ID 28154 — high confidence

連橫由於書寫《臺灣阿片特許問題》受讚揚而前往中國，而連橫的外孫女則認爲該著作是連橫的頂尖之作。

**My label:** refutes. **Likely wrong submissions:** 2, 4.
Labels 1–6 (S=supports, R=refutes, N=NEI): R / N / R / N / R / R.

The source says ostracism rather than praise, and the granddaughter alleges an imposture rather than calling it a masterpiece.

- `臺灣阿片特許問題 [4]`: 並因受衆人排擠 ， 遠赴中國 ， 惟作家林文月 （ 連橫外孫女 ） 與親連家的學者鄭喜夫說 《 鴉片有益論 》 爲 「 冒名之作 」 ， 是有人陷害連橫 。

### ID 3527 — high confidence

溶液爲一種純物質分佈在另一純物質，形成均勻單相化合物。

**My label:** refutes. **Likely wrong submissions:** 1, 2, 3, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): S / S / S / S / S / R.

The source calls a solution a homogeneous mixture, not a compound. Dissolved pure substances do not make the resulting mixture a chemical compound.

- `溶液 [0]`: 溶液  ， 又稱爲單一相均勻混和物  ， 是將一種純物質以分子或離子的狀態均相 、 穩定的分佈在另一種純物質得到的分散體系 ； 可能是固態 、 液態或是氣態甚至是其組合 ； 可能導電也可能不導電 ； 可能是固體 、 膠體或具流動性 。
- `溶液 [1]`: 溶液不是純物質 ， 不具有一定的組成及一定的性質 。

### ID 26598 — medium confidence

1455年漢南君被流放，四年後癌症去世，享年30。

**My label:** NOT ENOUGH INFO. **Likely wrong submissions:** 6.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / N / N / N / N / R.

The supplied article says died of illness, which neither establishes nor rules out cancer. Refutes is too strong from this evidence alone.

- `漢南君 [2]`: 1459年5月29日 （ 世祖五年 ） 病逝 ， 年三十 。

### ID 20335 — medium confidence

燕山大學知名校友李書福是物理學碩士畢業，於1996年創辦吉利汽車。

**My label:** NOT ENOUGH INFO. **Likely wrong submissions:** 2, 3, 4, 5.
Labels 1–6 (S=supports, R=refutes, N=NEI): N / R / R / R / R / N.

The source gives a Master of Science, not specifically a physics master’s degree. Science does not entail physics; no explicit conflicting field is supplied.

- `李書福 [1]`: 哈爾濱理工大學管理工程學學士 ， 燕山大學理學碩士 ， 哈爾濱工業大學博士 。
- `吉利汽車 [0]`: 吉利汽車 ， 是一家中華人民共和國的民營汽車製造商 ， 成立於1996年 ， 是吉利控股集團旗下的子公司 。

## Limits and appropriate use

Corpus-relative truth matters: do not silently replace the provided snapshot with current world facts. Some source passages are incomplete or internally questionable. An unlisted case was not judged correct. A plausible NEI decision cannot be proved by failing to find evidence in a small retrieved set. High confidence is qualitative, not a calibrated probability.

These test-based judgments should guide error categories and train/dev ablations. They are not ground truth and should not be added to training as labeled examples or used to claim measured test accuracy. No alternative submission was generated.

Files: `likely_errors.csv` for filtering; `manual_findings.json` for full source text and reasoning; `dossiers.json` for all claims and unioned submitted evidence. `write_findings.py` stores the authored judgments, while `prepare_test_review.py` reconstructs the dossier inputs.
