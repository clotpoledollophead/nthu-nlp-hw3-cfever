"""Label-free, bounded bridge-sentence replacement for submission 12."""
def bounded_bridge_selection(original, additional, top_k=5, margin=0.5):
    """Retain the original anchor; admit at most one genuinely new coordinate.

    Scores remain unchanged. Output puts the selected set first, then the remaining
    candidates, so downstream [:top_k] respects the constraint. The result is not an
    unrestricted score ranking. No labels or gold evidence influence selection.
    """
    if top_k < 1 or margin < 0:
        raise ValueError('top_k must be positive and margin nonnegative')
    # Preserve baseline order/ties; deduplicate without introducing a second policy.
    baseline, seen = [], set()
    for item in original:
        key = (item[1], item[2])
        if key not in seen:
            baseline.append(item)
            seen.add(key)
    best_new = {}
    for item in additional:
        key = (item[1], item[2])
        if key not in seen and (key not in best_new or item[0] > best_new[key][0]):
            best_new[key] = item
    bridges = sorted(best_new.values(), key=lambda x: -x[0])
    selected = list(baseline[:top_k])
    audit = {'accepted': False, 'reason': 'no_new_bridge', 'margin': margin,
             'old_topk': [[p, s] for _, p, s in selected], 'admitted': None, 'displaced': None}
    if bridges:
        candidate = bridges[0]
        if len(selected) < top_k:
            selected.append(candidate)
            audit.update(accepted=True, reason='fill_empty_slot', admitted=list(candidate))
        elif top_k == 1:
            audit['reason'] = 'protected_anchor_only'
        else:
            # Exclude baseline top1 anchor from displacement.
            weakest_index = min(range(1, len(selected)), key=lambda i: (selected[i][0], -i))
            weakest = selected[weakest_index]
            audit.update(bridge_score=float(candidate[0]), displaced_score=float(weakest[0]),
                         score_gap=float(candidate[0] - weakest[0]))
            if candidate[0] > weakest[0] + margin:
                selected[weakest_index] = candidate
                audit.update(accepted=True, reason='score_margin_passed',
                             admitted=list(candidate), displaced=list(weakest))
            else:
                audit['reason'] = 'score_margin_not_passed'
    # Stable score order within the chosen set. Original anchor is retained even
    # when the admitted bridge scores above it.
    selected = sorted(selected, key=lambda x: -x[0])
    selected_keys = {(p, s) for _, p, s in selected}
    remainder = [x for x in baseline + bridges if (x[1], x[2]) not in selected_keys]
    remainder.sort(key=lambda x: -x[0])
    audit['new_topk'] = [[p, s] for _, p, s in selected]
    assert len(selected) <= top_k
    assert sum((p, s) not in seen for _, p, s in selected) <= 1
    if baseline:
        assert (baseline[0][1], baseline[0][2]) in selected_keys
    return (selected + remainder if len(selected) == top_k else selected), audit
