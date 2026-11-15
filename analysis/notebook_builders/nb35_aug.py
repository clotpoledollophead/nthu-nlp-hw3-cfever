# Written with help from Claude (Anthropic), a generative AI assistant.
# 35：否定／數量詞與數字的訓練資料（規則產生，只用 train）。接在 N 組（W 方式）資料之後。
#   1. 否定插入：supports claim 插入否定 → refutes（證據＝標準證據）；其中一半另加 NEI 版本（去掉標準證據）以免「有否定詞＝refutes」。
#   2. 否定移除：含否定的 supports claim 去掉否定 → refutes；含否定的 refutes claim 去掉否定 → supports。
#   3. 單句 refutes claim 插入否定 → supports（讓 supports 也有否定詞）。
#   4. 數字：supports claim 的年份 西元↔民國、中文數字↔阿拉伯數字 → supports（同義）；改中文數字、民國年 → refutes。
import re as _re
_CJK = "一-鿿"
_NEG_VERBS = ["擔任", "參加", "加入", "出演", "主演", "獲得", "參與", "出版", "發行", "畢業", "創立", "成立", "贏得", "發現",
              "發明", "演出", "出席", "就讀", "設立", "興建", "建立", "完成", "推出", "取得", "前往", "離開", "結婚", "去世"]
_NOT_VERBS = ["位於", "屬於", "包括", "包含", "使用", "擁有", "具有", "支持", "相同", "需要", "喜歡", "認為", "允許", "存在"]
_NEG_ANY = _re.compile(r"不|未|沒|無|非|從未|並未")
_NEG_INSERT = [
    ("曾經→從未", _re.compile(r"曾經"), "從未"),
    ("曾→從未", _re.compile(rf"(?<=[{_CJK}])曾(?=[在於任獲是為參擔出與經被])"), "從未"),
    ("已→尚未", _re.compile(rf"(?<![而])已(?:經)?(?=[{_CJK}])(?![故知往婚])"), "尚未"),
    ("被→未被", _re.compile(r"(?<![不未沒])被"), "未被"),
    ("動詞→沒有", _re.compile(rf"(?<![不未沒無非])(?:{'|'.join(_NEG_VERBS)})"), None),
    ("動詞→不", _re.compile(rf"(?<![不未沒無非並])(?:{'|'.join(_NOT_VERBS)})"), None),
    ("是→不是", NEGATABLE_IS, "不是"),
]
_NEG_REMOVE = [
    ("從未→曾經", _re.compile(r"從未|從來沒有|未曾"), "曾經"),
    ("並未→", _re.compile(r"並未|並沒有"), ""),
    ("不是→是", _re.compile(r"(?<![並])不是|並不是|並非"), "是"),
    ("沒有→有", _re.compile(rf"沒有(?=[{_CJK}\d])"), "有"),
    ("尚未→已經", _re.compile(r"尚未"), "已經"),
    ("未被→被", _re.compile(r"未被"), "被"),
    ("不＋動詞→動詞", _re.compile(rf"不(?=(?:{'|'.join(_NOT_VERBS + ['會', '能', '可以', '願意', '曾'])}))"), ""),
]
_NEG_INSERT_OK = lambda c: not _NEG_ANY.search(c)

def neg_insert(claim, rng):
    if not _NEG_INSERT_OK(claim):
        return None
    rules = list(_NEG_INSERT)
    rng.shuffle(rules)
    for name, pat, rep in rules:
        m = pat.search(claim)
        if m:
            new = rep if rep is not None else ("沒有" + m.group() if name == "動詞→沒有" else "不" + m.group())
            end = m.end() + (name == "動詞→沒有" and claim[m.end():m.end() + 1] == "了")   # 「沒有發現了」→「沒有發現」
            return name, claim[:m.start()] + new + claim[end:]
    return None

def neg_remove(claim, rng):
    if len(_NEG_ANY.findall(claim)) != 1:   # 只處理剛好一個否定的 claim
        return None
    for name, pat, rep in _NEG_REMOVE:
        m = pat.search(claim)
        if m:
            return name, claim[:m.start()] + rep + claim[m.end():]
    return None

_CN = "〇一二兩三四五六七八九十"
_CN_VAL = {"〇": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = "個次名位座部屆人家條本種所場首張項間支隻歲任季集"
_CN_NUM = _re.compile(rf"(?<![{_CN}第])([一二兩三四五六七八九]|十[一二三四五六七八九]?|[二三四五六七八九]十[一二三四五六七八九]?)(?=[{_UNITS}])")
_DIGIT_NUM = _re.compile(rf"(?<![\d.])([1-9]\d?)(?=[{_UNITS}])")
_AD_YEAR = _re.compile(r"(?<![\d民國])(19[1-9]\d|20[0-2]\d)年")
_ROC_YEAR = _re.compile(r"民國(\d{1,3})年")

def cn_value(s):
    if "十" not in s:
        return _CN_VAL[s]
    a, _, b = s.partition("十")
    return (_CN_VAL[a] if a else 1) * 10 + (_CN_VAL[b] if b else 0)

def to_cn(n):
    digits = "〇一二三四五六七八九"
    if n < 10:
        return digits[n]
    tens, ones = divmod(n, 10)
    return ("" if tens == 1 else digits[tens]) + "十" + (digits[ones] if ones else "")

def num_paraphrase(claim, rng):
    """同義的數字寫法 → supports。"""
    for name, pat, fn in rng.sample([
            ("西元→民國", _AD_YEAR, lambda m: f"民國{int(m.group(1)) - 1911}年"),
            ("民國→西元", _ROC_YEAR, lambda m: f"{int(m.group(1)) + 1911}年"),
            ("中文數字→阿拉伯數字", _CN_NUM, lambda m: str(cn_value(m.group(1)))),
            ("阿拉伯數字→中文數字", _DIGIT_NUM, lambda m: to_cn(int(m.group(1))))], 4):
        m = pat.search(claim)
        if m:
            return name, claim[:m.start()] + fn(m) + claim[m.end():]
    return None

def num_change(claim, rng):
    """改中文數字的數量、民國年、或把西元年寫成錯的民國年 → refutes。"""
    for name in rng.sample(["中文數字", "民國年", "西元→錯的民國年"], 3):
        if name == "中文數字" and (m := _CN_NUM.search(claim)):
            v = cn_value(m.group(1))
            new = v + rng.choice([-1, 1]) * rng.randint(1, max(1, v // 2 + 1))
            if new > 0 and new != v:
                return name, claim[:m.start()] + to_cn(new) + claim[m.end():]
        if name == "民國年" and (m := _ROC_YEAR.search(claim)):
            v = int(m.group(1))
            new = v + rng.choice([-1, 1]) * rng.randint(1, 10)
            if new > 0:
                return name, claim[:m.start()] + f"民國{new}年" + claim[m.end():]
        if name == "西元→錯的民國年" and (m := _AD_YEAR.search(claim)):
            new = int(m.group(1)) - 1911 + rng.choice([-1, 1]) * rng.randint(1, 10)
            if new > 0:
                return name, claim[:m.start()] + f"民國{new}年" + claim[m.end():]
    return None

AUG35_CAPS = {"否定插入→refutes": 3000, "否定插入→NEI": 1500, "否定移除→refutes": 800, "否定移除→supports": 800,
              "refutes 插入否定→supports": 500, "數字同義→supports": 1500, "數字改變→refutes": 1500}

def build_aug35(data, ranked_list):
    """回傳 (claims, contexts, targets, counts, examples)。每一個來源 claim 最多用一次。"""
    data = data.reset_index(drop=True)
    rng = random.Random(SEED + 35)
    sources = []
    for i, row in enumerate(data.itertuples()):
        label = row.label.upper()
        if label == "NOT ENOUGH INFO":
            continue
        group = find_gold_group(row)
        if group is not None:
            sources.append((i, label, group))
    rng.shuffle(sources)
    out_c, out_x, out_t, counts, examples = [], [], [], collections.Counter(), collections.defaultdict(list)

    def add(kind, claim, evidence, label, rule, original):
        if counts[kind] >= AUG35_CAPS[kind] or not evidence:
            return False
        out_c.append(claim); out_x.append(build_context(evidence)); out_t.append(label_to_id[label])
        counts[kind] += 1
        if len(examples[kind]) < 3:
            examples[kind].append((rule, original, claim))
        return True

    for i, label, group in sources:
        claim = data.at[i, "claim"]
        gold_ev = gold_first_evidence(group, ranked_list[i])
        all_gold = {(item[2], item[3]) for g in data.at[i, "evidence"] for item in g}
        no_gold_ev = [e for e in ranked_list[i] if tuple(e) not in all_gold][:EVIDENCE_TOP_K]
        if label == "SUPPORTS":
            r = neg_remove(claim, rng)
            if r and add("否定移除→refutes", r[1], gold_ev, "REFUTES", r[0], claim):
                continue
            r = neg_insert(claim, rng)
            if r and add("否定插入→refutes", r[1], gold_ev, "REFUTES", r[0], claim):
                if rng.random() < 0.5:
                    add("否定插入→NEI", r[1], no_gold_ev, "NOT ENOUGH INFO", r[0], claim)
                continue
            r = num_change(claim, rng) if rng.random() < 0.5 else None
            if r and add("數字改變→refutes", r[1], gold_ev, "REFUTES", r[0], claim):
                continue
            r = num_paraphrase(claim, rng)
            if r and add("數字同義→supports", r[1], gold_ev, "SUPPORTS", r[0], claim):
                continue
        else:   # REFUTES
            r = neg_remove(claim, rng)
            if r and add("否定移除→supports", r[1], gold_ev, "SUPPORTS", r[0], claim):
                continue
            if len(claim) <= 30 and not _re.search(r"[，,、；;]", claim) and not _NEG_ANY.search(claim) \
                    and len(NEGATABLE_IS.findall(claim)) == 1:   # 只用「是→不是」：單句、剛好一個「是」
                m = NEGATABLE_IS.search(claim)
                r = ("是→不是", claim[:m.start()] + "不是" + claim[m.end():])
                if r:
                    add("refutes 插入否定→supports", r[1], gold_ev, "SUPPORTS", r[0], claim)
    return out_c, out_x, out_t, counts, examples
