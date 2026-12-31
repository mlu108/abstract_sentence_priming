"""Does steering one structure raise THAT structure the most?  Classic sentences, as heat_eq.py (Figure 9), but for every steering strength.   H3_END=2 H3_SETS=final H3_MODEL=joint H3_OUT=results/rep/joint_final python steer_cross.py --set 0..3 [--smoke]   (python code/jobs.py run cross)
-> $H3_OUT/cross/{set}.pt: R[strength] = change of log P(next sentence) [direction, item, next-sentence structure], 21 structures, 60 items.   set 0 = trained subspace, 1-3 = random subspaces"""
import argparse, random, time
import torch
import end_parts
from alllayers import Patch
from inventory import NAMES, natural_sentences, template
from prep_struct import tools
from sets2 import OUT, subspaces
from steer import CODE
ap = argparse.ArgumentParser(); ap.add_argument("--set", type=int, required=True); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda"; assert end_parts.MODE == 2; torch.set_grad_enabled(False)
model, D, _ = tools(dev); P = Patch(model, D.ids, dev); names = list(NAMES); n = 6 if a.smoke else 60; C = random.Random(2).sample(natural_sentences(D.ids)[2], n)
T = [[D.ids(" " + " ".join(template(s, 1, i))) for s in names] for i in range(n)]; base = P.score([(P.ctx(C[i]), None, t) for i in range(n) for t in T[i]]).view(n, -1); mu = []; keep = dict(P.memo)
for s in names: src = [" ".join(template(s, 0, i)) for i in range(60)]; mu.append(sum(P.ctx(t)[2] for t in src) / len(src)); P.memo.clear(); P.__dict__.get("grid", {}).clear()
mu = torch.stack(mu); vec = mu - mu.mean(0); vec[:, :, 0] = 0; k = ("rank 64", "random 64", "random 64, draw 22", "random 64, draw 23")[a.set]; u = subspaces(dev, [k])[k]; U = {l: u[l] for l in range(12)}; w = torch.einsum("slpd,lde,lfe->slpf", vec, u, u); R = {}
for st in ((2, 4) if a.smoke else (1, 2, 3, 4, 6, 8)):
    R[st] = torch.stack([P.score([(c, v, t) for i in range(n) for c in [P.ctx(C[i])] for v in [c[2] + st * w[j]] for t in T[i]], U).view(n, -1) - base for j in range(len(names))]); print(k, st, f"{time.time() - t0:.0f}s", flush=True)
o = CODE / OUT / ("cross_smoke" if a.smoke else "cross"); o.mkdir(parents=True, exist_ok=True)
torch.save(dict(R=R, names=names, sub=k, targets=[[" ".join(template(s, 1, i)) for s in names] for i in range(3)]), o / f"{a.set}.pt")
if not a.smoke and a.set == 0:                                                       # strength 2 must equal the "steer: rank 64" result of heat_eq.py
    z = torch.load(CODE / OUT / "heat/classic.pt", weights_only=False); q = torch.tensor(z["R"]["steer: rank 64"]); assert z["names"] == names; print("largest difference from heat_eq.py at strength 2:", float((q - R[2]).abs().max()))
print("finished")
