# Written with help from Claude (Anthropic), a generative AI assistant.
# 48 (CPU check): in 29e's 24e side (a+L+M+H+P+W), H and P have no OCNLI warm-up. K (26b) = W's recipe (OCNLI warm-up) with P's seed.
# Fixed before results: A = P -> K;  B = H -> K;  C = K added (a+L+M+H+P+W+K). 29e's swap flips copied as in merge47.py.
import os, runpy
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
members, r28, with_swap, report, base, t29 = m["members"], m["r28"], m["with_swap"], m["report"], m["base"], m["t29"]
members["K"] = m["c1"]["load"]("sub26b")
def r28x(sp, side24):
    import torch
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat(side24), flat("aLMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
print()
for name, side in (("A  P -> K", "aLMHKW"), ("B  H -> K", "aLMKPW"), ("C  + K", "aLMHPWK")):
    v = {sp: with_swap(sp, r28x(sp, side)) for sp in ("dev", "test")}
    report(name, [v["dev"]], v["test"])
