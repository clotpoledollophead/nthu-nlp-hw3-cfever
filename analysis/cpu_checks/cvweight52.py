# Written with help from Claude (Anthropic), a generative AI assistant.
# 52 (CPU check): is a tuned encoder weight better than the flat average out of sample? Fixed before results:
#   grid = flat mean (encoders ~1/4) and encoder weight w in {0.3, 0.4, 0.5, 0.6, 0.7}; 200 random 50/50 dev splits (seed 0);
#   pick the best grid point on half A (ties -> flat / smaller w), score it on half B against flat on half B.
# Encoder groups: a (20f), 49, 49g. 29e's swap flips copied (as in merge47.py).
import os, runpy, random, torch, numpy as np
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
c1, members, with_swap, gold = m["c1"], m["members"], m["with_swap"], m["gold"]
found = c1["found"]
members["n"], members["g"] = c1["load"]("sub49n"), c1["load"]("sub49gn")
mean = lambda gs: torch.stack([x["dev"].float() for g in gs for x in members[g]]).mean(0)
def hits(enc, w):
    side = lambda llm: mean(enc + llm) if w is None else w * mean(enc) + (1 - w) * mean(llm)
    p24, p27 = side("LMHPW"), side("LMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return ((with_swap("dev", p24.argmax(1)) == gold) & found).numpy().astype(int)
GRID = [None, 0.3, 0.4, 0.5, 0.6, 0.7]
rng = random.Random(0); n = len(gold)
splits = []
for _ in range(200):
    idx = list(range(n)); rng.shuffle(idx); splits.append((np.array(idx[:n // 2]), np.array(idx[n // 2:])))
for enc, name in (("a", "a (20f)"), ("n", "49"), ("g", "49g")):
    H = [hits(enc, w) for w in GRID]
    full = [int(h.sum()) for h in H]
    gains, picks = [], []
    for A, B in splits:
        k = max(range(len(GRID)), key=lambda j: (H[j][A].sum(), -j))
        picks.append(GRID[k]); gains.append(int(H[k][B].sum() - H[0][B].sum()))
    g = np.array(gains)
    print(f"{name:8s} full-dev strict by weight {dict(zip(['flat'] + GRID[1:], full))}")
    print(f"         out-of-sample gain of tuned vs flat (per half, 1500 claims): mean {g.mean():+.2f}, sd {g.std():.2f}, "
          f"tuned better {np.mean(g > 0):.0%} / equal {np.mean(g == 0):.0%} / worse {np.mean(g < 0):.0%}; "
          f"picks {dict(sorted(((str(p), picks.count(p)) for p in set(picks)), key=lambda kv: -kv[1]))}")
