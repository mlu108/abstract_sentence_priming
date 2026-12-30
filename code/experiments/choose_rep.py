"""Strongest layer of the two report models on the VALIDATION swaps (POS term + content-word term) -> results/{perlayer,joint}_layer.txt, results/rep_choice.csv    H3_TAGS=2 H3_CONTENT=1 python choose_rep.py"""
import tags2
import csv, torch
from alllayers import Patch
from prep_struct import POOL, tools
from steer import CODE
from sets2 import PROBES
from train_struct import Swaps
assert tags2.ON; torch.set_grad_enabled(False); dev = "cuda"; model, D, T = tools(dev); P = Patch(model, D.ids, dev); V = Swaps(P, T, torch.load(POOL / "struct_equal.pt", weights_only=False)["val"], "single"); rows = []
def val(U): r = [V.run(range(b, min(b + 32, len(V.X))), U, klw=True) for b in range(0, len(V.X), 32)]; return float(sum(x[0].sum() for x in r) / sum(x[1].sum() for x in r)), float(sum(x[3][0] for x in r) / sum(x[3][1] for x in r))
import train_struct; assert train_struct.CONTENT
ld = lambda f: torch.load(CODE / f)["U"]["natural"].to(dev)
for r, u in (("perlayer", torch.stack([ld(f"{PROBES}/perlayer_r64_l3/seed42/layer{l}.pt") for l in range(12)])), ("joint", ld(f"{PROBES}/joint_r64_l0.5/seed42/joint.pt"))):
    for n, x in [("all", {l: u[l] for l in range(12)}), *((str(l), {l: u[l]}) for l in range(12))]: a, b = val(x); rows.append((r, n, a, b, a + b)); print(f"{r} layers {n:4} POS {a:.3f} content {b:.3f} sum {a + b:.3f}", flush=True)
    L = min((q for q in rows if q[0] == r and q[1] != "all"), key=lambda q: q[4])[1]; (CODE / f"results/{r}_layer.txt").write_text(L + "\n"); print(r, "strongest layer", L)
csv.writer(open(CODE / "results/rep_choice.csv", "w")).writerows([("model", "layers", "POS term", "word change", "sum"), *rows])
