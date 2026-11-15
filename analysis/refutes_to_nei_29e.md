# REFUTES → NEI errors after submission 29e

<!-- Written with help from Claude (Anthropic), a generative AI assistant. -->

## Dev: all 151 errors

29e (24e → 28o → word-level swap detector with a paraphrase filter) has 151 REFUTES→NEI errors on dev, down from 24e's 169. The errors were bucketed automatically:
- **Retrieval:** is the gold proof among the 5 retrieved sentences?
- **Kind of change:** a negation word on one side only; numbers in the claim that are not in the proof; or a proof that spans several sentences.

The large "swap or meaning" bucket was then split by hand, using a random sample of 30.

| Kind of error | Count | Share | Examples (claim → proof) |
|---|---|---|---|
| **Retrieval miss**: no proof sentence in the top 5 | 12 | 8% | 泰坦尼克號於2000年建造完成 → (proof not retrieved) |
| **Retrieval partial**: multi-sentence proof, one part missing | 15 | 10% | 侯紹華在士林議會擔任議員 → needs 侯漢廷「字紹華」 from a second page |
| **Visible one-word swap**: proof found, the swapped word sits in the same slot | ~43 | ~28% | 錫克教徒定居於**聖母山** → **旁遮普邦**; 朱棣文在斯坦福當**掃地工** → **教授**; 彗星是**吉祥**的預兆 → **凶兆** |
| **Needs inference or world knowledge**: proof found | ~32 | ~21% | 第一次來到加拿大是**出道後** → **出生於加拿大**; 西洋棋人數須**大於兩位** → **二人**對弈; 黃初平 = 黃大仙 |
| **Negation / quantifier claims** | 21 | 14% | 廖文毅一生**未**踏足民主運動; 從**未**加入其他公司; **不只**1次水星凌日 |
| **Numbers, dates, counting** | 20 | 13% | 2006年發生了**2次**水星凌日 → a list with one 2006 date; 496章; 1590年 |
| **Multi-sentence reasoning**: all proof sentences found | 8 | 5% | 芝加哥GDP**倒數第一** → 最高的地區之一; 苯乙烯 (two sentences combined) |

Shares in the hand-split rows are approximate (±10 points), because they come from a sample of 30.

## Test: likely errors (no gold labels)

These come from manual reads of three groups of 28o/29e test predictions:
- a random 40 claims;
- 30 NEI predictions whose top sentence nearly matches the claim;
- the 29 claims that 28o changed.

The test errors look like the dev ones, but **visible one-word swaps dominate** (most of the errors found):
- 冰河時期 → 冷戰時期
- 主流 → 獨立
- 中華民國紅十字會 → 香港射擊聯合總會
- 城鎮 → 捷運車站
- 科學家 → 科研機構
- 腿長 → 身高
- 世界最大 → 東南亞最大
- 1931年春天 → 12月11日

Other errors seen:
- Numbers and dates: 梁詠琪 民國93年 = 2004年, which 28o labeled REFUTES instead of SUPPORTS.
- A few REFUTES given for details missing from the evidence (迪麗熱巴 1992年), and SUPPORTS given without coverage (39個校區).

Dev's rate is 151 / 3000 ≈ 5%. The 3003 real test claims (id < 32000) probably hold a similar ~150 REFUTES→NEI errors. Each fixed claim is worth about +0.00017 on public (public ≈ 0.5 + 0.5 × the score on real claims), so fixing all of them would add about +0.025.

## What each kind would need

| Kind | Share (dev) | What would fix it | Tried |
|---|---|---|---|
| Retrieval miss / partial | 18% | Better sentence retrieval for multi-page proofs (alias pages: 侯紹華 → 侯漢廷) | 20c second round (helped earlier) |
| Visible one-word swap | ~28% | A model that treats "a different value in the same slot" as a contradiction | Diff hints (27d/e), specialists (28b–k), swap rules (29–29e: about 4 claims), contrast pairs (28m/n: queued) |
| Inference / world knowledge | ~21% | A larger model or external knowledge | Not reachable under the 1B limit |
| Negation / quantifier | 14% | Training data with negated or quantified claims (從未, 不只, 唯一) | No |
| Numbers / counting | 13% | Normalizing numbers and dates, plus counting over lists | Number normalization only in the 29c paraphrase filter |
| Multi-sentence reasoning | 5% | Reasoning across several sentences | No |

**Main takeaway:** about half of the remaining REFUTES→NEI errors (the visible swaps, plus negation and numbers) have the proof in the retrieved evidence, with the contradiction written in plain words. The models still treat "a different value" as "not mentioned". String rules reach only a few of these, because most swaps do not align cleanly with the evidence sentence. The other half need better retrieval, inference or world knowledge.
