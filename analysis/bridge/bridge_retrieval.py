"""Deterministic, inference-only bridge proposal helpers. No labels or annotations."""
import re

BRIDGE_GENERIC_TITLES = {
    '中國','臺灣','台灣','美國','日本','香港','世界','人物','政治','文化','歷史','教育',
    '公司','電影','電視','演員','歌手','音樂','藝術','科學','生物','研究','大學','學校',
    '城市','國家','社會','人類','地區','出生','死亡','新聞','政府','企業','中文','英語',
    '數學','物理','化學','地理','經濟','宗教','文學','國際','語言','時間','姓名','姓氏',
}

def bridge_normalize(text):
    return re.sub(r'\s+', '', text)

def bridge_grams(text):
    text = bridge_normalize(text)
    return {text[i:i+2] for i in range(len(text)-1)}

def missing_clause(claim, anchor_text):
    """Lexical proxy, not a semantic claim-component parser. Never remove negation."""
    clauses = [s.strip() for s in re.split(r'[，,；;。]|(?:並且|而且|以及|但是|但卻)', claim) if len(bridge_normalize(s)) >= 6]
    if not clauses:
        return claim
    anchor = bridge_grams(anchor_text)
    # Least overlap first; ties prefer longer clauses then original order.
    return min(enumerate(clauses), key=lambda pair: (
        len(bridge_grams(pair[1]) & anchor) / max(1, len(bridge_grams(pair[1]))),
        -len(bridge_normalize(pair[1])), pair[0]))[1]

def propose_bridges(claim, scored, initial_pages, title_index, title_matches, sentence_lookup,
                    anchor_count=3, max_entities=2, max_pages=2):
    """Extract new indexed title mentions from anchor sentences; title lookup first.

    title_matches returns the baseline title-match dictionary. All decisions depend
    on claim text, initial retrieval and wiki text only, never gold labels/evidence.
    """
    claim_norm = bridge_normalize(claim)
    existing = set(initial_pages)
    ranked = []
    seen = set()
    for anchor_rank, (_, anchor_page, sid) in enumerate(scored[:anchor_count]):
        anchor = sentence_lookup(anchor_page, sid)
        matches = title_matches(anchor)
        titles = list(matches)
        for title, (start, length) in matches.items():
            if title in seen or title in BRIDGE_GENERIC_TITLES or not (2 <= len(title) <= 20):
                continue
            if title in claim_norm or title == bridge_normalize(anchor_page.split('_(')[0].replace('_',' ')):
                continue
            # Prefer maximal mentions, avoiding small common substrings of names.
            if any(other != title and title in other for other in titles):
                continue
            pages = title_index.get(title, [])
            if not pages or len(pages) > 3:
                continue
            seen.add(title)
            new = [p for p in pages if p not in existing and '(消歧義)' not in p]
            ranked.append((anchor_rank, -len(title), len(pages), start, title, anchor_page, sid, anchor, new))
    ranked.sort(key=lambda x: x[:5])
    entities, added, fallback = [], [], []
    for _, _, _, _, title, page, sid, anchor, new in ranked[:max_entities]:
        query = title + ' ' + missing_clause(claim, anchor)
        entities.append({'title': title, 'anchor_page': page, 'anchor_sid': sid,
                         'query': query, 'new_exact_title_pages': new})
        if new:
            # At most one exact page per entity, bounded overall.
            if len(added) < max_pages:
                added.append(new[0])
        else:
            fallback.append(query)
    return {'entities': entities, 'exact_pages': list(dict.fromkeys(added))[:max_pages],
            'fallback_queries': fallback[:max_entities]}

def merge_bridge_pages(initial_pages, exact_pages, dense_fallback_pages, max_pages=2):
    existing = set(initial_pages)
    added = []
    for page in list(exact_pages) + list(dense_fallback_pages):
        if page not in existing and page not in added:
            added.append(page)
            if len(added) >= max_pages:
                break
    return added

def merge_scored_evidence(original, additional):
    """Keep original candidates; deduplicate coordinates, retaining best score."""
    best = {}
    for score, page, sid in list(original) + list(additional):
        key = (page, sid)
        if key not in best or score > best[key]:
            best[key] = score
    return sorted([(score, p, sid) for (p, sid), score in best.items()], key=lambda x: -x[0])
