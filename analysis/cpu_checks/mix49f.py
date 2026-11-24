# Written with help from Claude (Anthropic), a generative AI assistant.
# Diagnostic (chosen after seeing 49f's diverged MacBERT, not fixed in advance): 49f's encoders with 49's MacBERT in place of 49f's dead one.
import glob, os, runpy, torch
S = os.path.dirname(os.path.abspath(__file__))
m = runpy.run_path(os.path.join(S, "merge47.py"), run_name="m47")
members, report, with_swap, add41, d41, t41, gold = m["members"], m["report"], m["with_swap"], m["add41"], m["d41"], m["t41"], m["gold"]
load = lambda f: torch.load(f, map_location="cpu", weights_only=True)
F = {f.split("_")[-2]: f for f in glob.glob("bert_student_output/cache/cls_probs/cls_probs_sub49fn_*[!n].pt")}
N = {f.split("_")[-2]: f for f in glob.glob("bert_student_output/cache/cls_probs/cls_probs_sub49n_*[!n].pt")}
members["x"] = [load(N[k] if "macbert" in k else F[k]) for k in sorted(F)]
for k in sorted(F):
    print(k[:40], "49f %.4f" % (load(F[k])["dev"].argmax(1) == gold).float().mean().item(), "| 49 %.4f" % (load(N[k])["dev"].argmax(1) == gold).float().mean().item())
def r28n(sp, enc):
    flat = lambda gs: torch.stack([x[sp].float() for g in gs for x in members[g]]).mean(0)
    p24, p27 = flat(enc + "LMHPW"), flat(enc + "LMXY")
    rows = (p24.argmax(1) == 2) & (p27.argmax(1) != 2); p24[rows] = p27[rows]
    return p24.argmax(1)
members["n"] = [load(N[k]) for k in sorted(N)]
alone = lambda g: int(((torch.stack([x["dev"].float() for x in members[g]]).mean(0).argmax(1) == gold) & m["c1"]["found"]).sum())
print("\nencoder group alone: 49", alone("n"), "| 49f + 49's MacBERT", alone("x"))
print()
for name, g in (("49 (copied swap flips)", "n"), ("49f + 49's MacBERT", "x")):
    v = {sp: with_swap(sp, r28n(sp, g)) for sp in ("dev", "test")}
    report(name, [v["dev"]], v["test"])
