# Written with help from Claude (Anthropic), a generative AI assistant.
# Submission 37：對比式證據（VitaminC, Schuster et al., NAACL 2021 的作法，只用 train 與既有的差異提示快取）。
# 同一個 claim 配上只差一個詞的兩份證據，標籤不同，讓模型必須讀證據裡那個詞。
AUG37_CAPS = {"refutes 改證據→supports": 1500, "supports 改證據→refutes": 500, "refutes 刪子句→NEI": 1000}
_PAIR37 = re.compile(r"^【差異】(.*)　$")
_CLAUSE37 = re.compile(r"(?<=[，；。])")

def _pairs37(hint):
    m = _PAIR37.match(hint)
    return [tuple(p.split("↔")) for p in m.group(1).split("；") if p.count("↔") == 1] if m else []

import opencc as _opencc37
_t2s37 = _opencc37.OpenCC("t2s").convert
_CILIN37_URL = "https://raw.githubusercontent.com/JoeWoo/tyccl/master/lib/cilin.txt"   # 哈工大同義詞詞林（擴展版），與 29c 相同
_cilin37_path = OUTPUT_DIR / "data" / "cilin.txt"
if not _cilin37_path.exists():
    import urllib.request
    _cilin37_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_CILIN37_URL, _cilin37_path)
_cilin37 = collections.defaultdict(set)
for _line in _cilin37_path.read_text(encoding="utf-8").splitlines():
    _parts = _line.split()
    if _parts and len(_parts[0]) == 8 and _parts[0][7] == "=":
        for _w in _parts[1:]:
            _cilin37[_w].add(_parts[0][:7])

def _synonym37(a, b):
    """同義詞（詞林同一組）或一個詞包含另一個：不是矛盾的替換。"""
    return a in b or b in a or bool(_cilin37.get(_t2s37(a), set()) & _cilin37.get(_t2s37(b), set()))

def _ok_word37(w):
    # 2–4 個字、不含標點／數字／虛詞：差異提示的斷詞片段（「白話字在」「的數」）不拿來改證據。
    return 2 <= len(w) <= 4 and not re.search(r"[\s，。；：、（）()《》「」·\d在於是的對並非有爲屬與和及其之了也都將被把從向以而或但就才又還]", w)

def build_aug37(claims, contexts, targets, n_original, hints, with_nei, seed=SEED + 37):
    """claims/contexts/targets：N 組完整訓練資料；只使用前 n_original 筆（原始 train）。hints：同一份資料的差異提示。"""
    rng = random.Random(seed)
    sup_i, ref_i, nei_i = label_to_id["SUPPORTS"], label_to_id["REFUTES"], label_to_id["NOT ENOUGH INFO"]
    out, counts, examples = [], collections.Counter(), collections.defaultdict(list)
    substitutes = collections.defaultdict(collections.Counter)   # 證據用詞 b → 標註者換上的詞 a
    refute_rows = []
    for j in range(n_original):
        if targets[j] != ref_i:
            continue
        pairs = [(a, b) for a, b in _pairs37(hints[j]) if _ok_word37(a) and _ok_word37(b)]
        if len(pairs) != 1:
            continue
        a, b = pairs[0]
        claim, context = claims[j], contexts[j]
        # claim 用 a、證據用 b；a 不在證據裡、b 不在 claim 裡，才是單純的替換。
        if abs(len(a) - len(b)) > 1 or claim.count(a) != 1 or b in claim or a in context or not 1 <= context.count(b) <= 3 or _synonym37(a, b):
            continue
        if not set(a) & set(b):          # 有共同字的替換（時期↔期間）常是改寫，不拿來改 supports 的證據
            substitutes[b][a] += 1
        refute_rows.append((j, a, b))
    order = rng.sample(refute_rows, len(refute_rows))
    for j, a, b in order:                                    # 1) 證據改成 claim 的說法 → supports
        if counts["refutes 改證據→supports"] < AUG37_CAPS["refutes 改證據→supports"]:
            out.append((claims[j], contexts[j].replace(b, a), sup_i)); counts["refutes 改證據→supports"] += 1
            examples["refutes 改證據→supports"].append((claims[j], f"{b}→{a}"))
    if with_nei:                                             # 2) 刪掉證據中講到 b 的子句 → NEI（證據沒有談到這件事）
        for j, a, b in order:
            if counts["refutes 刪子句→NEI"] >= AUG37_CAPS["refutes 刪子句→NEI"]:
                break
            pieces = _CLAUSE37.split(contexts[j])
            kept = [p for p in pieces if b not in p]
            if len(kept) == len(pieces) or len("".join(kept)) < 0.5 * len(contexts[j]):
                continue
            out.append((claims[j], "".join(kept), nei_i)); counts["refutes 刪子句→NEI"] += 1
            examples["refutes 刪子句→NEI"].append((claims[j], f"刪去含「{b}」的子句"))
    sup_rows = []
    for j in range(n_original):                              # 3) supports：把證據裡與 claim 共有的詞換掉 → refutes
        if targets[j] != sup_i or hints[j]:
            continue
        claim, context = claims[j], contexts[j]
        title = context.split("：", 1)[0]
        cands = [b for b in substitutes if b in claim and claim.count(b) == 1 and 1 <= context.count(b) <= 3
                 and b not in title and not claim.startswith(b)]
        cands = [b for b in cands if not any(a in context or a in claim for a in substitutes[b])]
        if len(cands) == 1:
            sup_rows.append((j, cands[0]))
    for j, b in rng.sample(sup_rows, len(sup_rows)):
        if counts["supports 改證據→refutes"] >= AUG37_CAPS["supports 改證據→refutes"]:
            break
        a = substitutes[b].most_common(1)[0][0]
        out.append((claims[j], contexts[j].replace(b, a), ref_i)); counts["supports 改證據→refutes"] += 1
        examples["supports 改證據→refutes"].append((claims[j], f"{b}→{a}"))
    rng.shuffle(out)
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out], counts, examples
