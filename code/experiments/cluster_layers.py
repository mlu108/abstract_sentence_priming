"""Appendix A: do sentences cluster by structure, layer by layer?   cluster_layers.py synth|abstract|natural [draw of sentences 0-2] -> results/cluster_layers/{part}_{draw}.{csv,pt}

synth    512 invented sentences, all exactly 11 tokens, fully balanced: 8 structures x 8 noun sets x 4 opening words x 2 versions. The SAME sentences are grouped by structure, by shared nouns, by shared opening word.
natural  held-out sentences (9-13 tokens, mean of every length removed), 12 groups each: same structure / same content word / same three-word phrase / same first two words.
abstract 480 invented sentences, all exactly 9 tokens, 6 structures without an obligatory function word; articles, auxiliaries, prepositions, nouns, verbs all vary. Structure is scored ONLY on pairs of sentences that share no word at all (word overlap alone = 50).
Every sentence is followed by the same next sentence (4 of them, one at a time, results averaged). Read at: ctx_mean = mean over the sentence, ctx_last = its full stop, next1 = first word of the next sentence, next_last = full stop of the next sentence.
         synth only, "mixed": the 4 next sentences together, grouped by the next sentence itself, or by structure across DIFFERENT next sentences; and the share of variance explained by each factor.
Scores   auc  = % of cases in which two sentences of one group are closer (cosine) than two sentences of different groups; 50 = no clustering, 100 = perfect.  auc_w: the same after giving all directions equal variance
         knn  = % of the 5 nearest neighbours in the same group, minus chance;   ari = k-means against the groups (0 chance, 1 perfect)
         Fair pairs: for structure, only pairs without a common noun / verb / opening; for the other groupings, only pairs with DIFFERENT structures.
Spaces   joint (seeds 42-44), per-layer training, PCA 64, whole activation, 20 random subspaces; words = overlap of the words themselves (no model)."""
import csv, itertools, random, sys, time, warnings; warnings.filterwarnings("ignore")
from collections import Counter
import numpy as np, torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from prep_equal import split
from sets2 import KEYS, MODEL, load
from steer import CODE, HOOK, Data, load_hooked_transformer_model
part = sys.argv[1]; O = CODE / "results/cluster_layers"; O.mkdir(parents=True, exist_ok=True); torch.set_grad_enabled(False); dev = "cuda"; t0 = time.time(); SD = int(sys.argv[2]) if len(sys.argv) > 2 else 0; rng = random.Random(SD); NL = 12
model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); D = Data(tok, 42)
NEXT = [" The doctor was called by the teacher.", " The teacher gave the doctor a book.", " It is very cold in the city today.", " They walked to the old house together."]
S = {f"joint {q}": load(MODEL["joint"], q, dev).float() for q in (42, 43, 44)}; S["per-layer"] = load(MODEL["perlayer"], 42, dev).float()
S["PCA 64"] = torch.load(CODE / "probes/pca_r64/pca.pt", weights_only=False)["U"]["natural"].to(dev).float(); S["whole"] = None
S |= {f"random {g}": torch.linalg.qr(torch.randn(12, 768, 64, generator=torch.Generator().manual_seed(g)))[0].to(dev) for g in range(21, 41)}

def synth():
    N = [("monk", "hat", "queen"), ("pilot", "letter", "nurse"), ("farmer", "horse", "boy"), ("doctor", "key", "guard"), ("artist", "painting", "judge"), ("soldier", "rifle", "widow"), ("teacher", "book", "student"), ("chef", "knife", "waiter")]
    V = "sold found moved lost hidden stolen painted bought cleaned washed destroyed noticed carried dropped wanted".split(); G = "gave sent showed offered handed brought sold".split(); ADJ = "old small young famous strange quiet tall poor heavy expensive dirty beautiful cheap".split(); P = "looked seemed".split(); W = "stood waited slept sat".split(); R = "near behind beside above".split()
    F = {"active": ("A has v P", 2), "passive": ("P was v by A", 1), "DO": ("A g R P", 1), "PO": ("A g P to R", 0), "'s": ("A 's p l a", 2), "of": ("P of A l a", 1), "modal": ("A should have v P", 1), "V PP": ("A w r P", 2)}; out = []
    for (s, (f, k)), (i, (a, p, r)), o, v in itertools.product(F.items(), enumerate(N), ("Yesterday", "Later", "Today", "Recently"), range(2)):
        verb = {"v": rng.choice(V), "g": rng.choice(G), "w": rng.choice(W)}; noun = {"A": a, "P": p, "R": r, "p": p}; sl = f.split(); np_ = [j for j, x in enumerate(sl) if x in "APRp" and len(x) == 1]; ad = set(rng.sample(np_, k)); w = []
        for j, x in enumerate(sl):
            if x in noun: w += ([] if x == "p" else ["the"]) + ([rng.choice(ADJ)] if j in ad else []) + [noun[x]]
            else: w.append(verb.get(x) or {"l": rng.choice(P), "a": rng.choice(ADJ), "r": rng.choice(R)}.get(x) or x)
        t = f"{o}, {' '.join(w)}.".replace(" 's", "'s"); q = D.ids(t); assert len(q) == 11, (t, len(q)); used = next((verb[x] for x in sl if x in verb), ""); out.append(dict(text=t, q=q, structure=s, nouns=i, opening=o, verb=used, words=set(t.lower().replace("'s", " 's").strip(".").replace(",", "").split())))
    return out
norm = lambda w: w.strip(".,!?;:\"'()").lower()

def abstract():
    A, P = "monk pilot farmer soldier teacher chef nurse sailor".split(), "hat letter horse key painting rifle book knife guitar sword".split(); RC = "queen boy guard judge widow student waiter king girl".split(); DET = "the this that his her our their my your every".split(); PV = "sold found moved lost painted bought cleaned dropped noticed wanted carried".split(); BV = "sell find move lose paint buy clean drop notice want carry".split(); G = "gave sent showed offered handed brought".split(); ADJ = "old small young famous strange quiet tall poor heavy expensive dirty beautiful cheap".split(); ADV = "again yesterday today twice recently there".split()
    F = {"active": "A v P", "short passive": "P u v", "DO": "A g R P", "V PP": "A w r P", "adjective": "A l a", "modal": "A m b P"}; out = []
    for s, f in F.items():
        for i in range(80):
            C = dict(v=PV, u="was got is".split(), g=G, w="stood waited slept sat worked".split(), r="near behind beside above under".split(), l="was seemed looked is felt".split(), a=ADJ, m="should might could must will can".split(), b=BV); no = {"A": A[i % 8], "P": rng.choice(P), "R": rng.choice(RC)}; sl = f.split(); npn = [x for x in sl if x in "APR"]; k = 9 - 1 - len(sl) - len(npn); extra = rng.choice([e for e in ([a, b] for a in range(2 * len(npn) + 1) for b in range(3)) if sum(e) == k]); ad = Counter(rng.sample(npn * 2, extra[0])); dt = rng.sample(DET, 3); aj = rng.sample(ADJ, 6); w = []
            for x in sl: w += [dt.pop(), *[aj.pop() for _ in range(ad[x])], no[x]] if x in "APR" else [aj.pop() if x == "a" else rng.choice(C[x])]
            w += rng.sample(ADV, extra[1]); t = " ".join(w).capitalize() + "."; q = D.ids(t); assert len(q) == 9, (t, len(q)); out.append(dict(text=t, q=q, structure=s, nouns=no[sl[0]], words={x.lower() for x in w}))
    return out

def groupings():
    """-> name -> (sentences, labels, fair-pair matrix)"""
    if part == "synth":
        X = synth(); [print(x["structure"], "|", x["text"]) for x in X[::61]]; M = {k: np.array([x[k] for x in X]) for k in ("structure", "nouns", "opening", "verb")}; ne = {k: v[:, None] != v[None] for k, v in M.items()}
        return X, {"structure": (np.arange(len(X)), M["structure"], ne["nouns"] & ne["opening"] & (ne["verb"] | (M["verb"] == "")[:, None])), "nouns": (np.arange(len(X)), M["nouns"], ne["structure"] & ne["opening"]), "opening": (np.arange(len(X)), M["opening"], ne["structure"] & ne["nouns"])}
    if part == "abstract":
        X = abstract(); [print(x["structure"], "|", x["text"]) for x in X[::37]]; y, no = (np.array([x[k] for x in X]) for k in ("structure", "nouns")); dj = np.array([[not a["words"] & b["words"] for b in X] for a in X]); keep = np.where(np.array([str(x) in "monk pilot farmer soldier teacher chef nurse sailor".split() for x in no]))[0]
        return X, {"structure, no shared word": (np.arange(len(X)), y, dj), "nouns": (keep, no[keep], (y[:, None] != y[None])[np.ix_(keep, keep)])}
    pt, _ = split(D); R = [r for r in pt["seen"] + pt["unseen"] if 9 <= len(r["q"]) <= 13]
    hd = {r["doc"] for r in pt["seen"]}; seen = set(); R = [r for r in R if not (r["text"] in seen or seen.add(r["text"]))]; inv = {v: k for k, v in KEYS.items()}; X, res = [], {}
    for r in R: w = [norm(x) for x in r["text"].split()]; r["tri"] = {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}; r["two"] = " ".join(w[:2]); r["words"] = set(w)
    def add(name, lab, groups, fair):
        B = {g: [r for r in R if lab(r, g)] for g in groups}; B = {g: v for g, v in B.items() if len(v) >= 15}; n = 40; I, y, used = [], [], set()
        for g in sorted(B, key=lambda g: len(B[g])):
            v = [r for r in B[g] if r["text"] not in used]; v = rng.sample(v, min(n, len(v))); used |= {r["text"] for r in v}; I += range(len(X), len(X) + len(v)); X.extend(v); y += [g] * len(v)
        Z = [X[i] for i in I]; keep = [j for j, g in enumerate(y) if y.count(g) >= 15]; I, y, Z = ([a[j] for j in keep] for a in (I, y, Z)); res[name] = (np.array(I), np.array(y), np.array([[fair(a, b) for b in Z] for a in Z])); print(name, dict(Counter(y)))
    top = lambda f, k=12: [g for g, _ in Counter(g for r in R for g in f(r)).most_common(k)]
    NOT = set("already between second little used let's times another without during under before after below around isn't often he's currently several almost actually".split()); cw = [w for w in top(lambda r: r["c"], 60) if w not in NOT]; print("frequent words:", cw); cw = cw[:12]
    ph = []                                                                              # phrases that do not overlap
    for g in top(lambda r: r["tri"], 80):
        if len(ph) < 12 and all(len(set(g.split()) & set(h.split())) < 2 for h in ph): ph.append(g)
    add("structure", lambda r, g: inv.get(r["key"]) == g, list(KEYS), lambda a, b: not a["c"] & b["c"] and a["two"] != b["two"]); ds = lambda a, b: a["key"] != b["key"]
    I, y, _ = res["structure"]; res["structure, no shared word"] = (I, y, np.array([[not X[i]["words"] & X[j]["words"] for j in I] for i in I])); add("content word", lambda r, g: g in r["c"], cw, ds); add("three-word phrase", lambda r, g: g in r["tri"], ph, ds); add("first two words", lambda r, g: r["two"] == g, top(lambda r: [r["two"]]), ds); return X, res

X, GR = groupings(); n = len(X); POS = ("ctx_mean", "ctx_last", "next1", "next_last"); Q = [x["q"] for x in X]; Ln = np.array([len(q) for q in Q]); NX = [tok.encode(s, add_special_tokens=False) for s in NEXT]; print(f"{n} sentences {time.time() - t0:.0f}s", flush=True)
H = torch.zeros(len(NEXT), n, NL, 4, 768)                                             # [next, sentence, layer, position, d]
for k, s in enumerate(NX):
    for ln in sorted(set(Ln)):
        I = np.where(Ln == ln)[0]
        for b in range(0, len(I), 256):
            J = I[b:b + 256]; z = {}; f = lambda h, hook, l: z.__setitem__(l, torch.stack([h[:, 1:ln].mean(1), h[:, ln - 1], h[:, ln], h[:, -1]], 1))
            model.run_with_hooks(torch.tensor([Q[i] + s for i in J], device=dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: f(h, hook, l)) for l in range(NL)]); H[k, J] = torch.stack([z[l] for l in range(NL)], 1).cpu()
ST = torch.from_numpy

def prep(x, u, ln=None):
    """centre (and remove the mean of every length), project"""
    x = x - x.mean(0)
    if ln is not None:
        for v in np.unique(ln): m = ST(ln == v).to(dev); x[m] -= x[m].mean(0)
    if x.norm(dim=1).max() < 1e-2: x = x * 0                                             # the same state for every sentence (layer 0): no information
    return x if u is None else x @ u
cos = lambda x: (lambda z: z @ z.T)(x / x.norm(dim=1, keepdim=True).clamp_min(1e-9))
def white(x):
    """all directions with equal variance (at most the 64 strongest)"""
    x = x.double()
    if float(x.abs().max()) == 0: return x.float()
    if x.shape[1] <= 64: w, v = torch.linalg.eigh(x.T @ x); return (x @ v[:, w > w[-1] * 1e-8] / w[w > w[-1] * 1e-8].sqrt()).float()
    w, u = torch.linalg.eigh(x @ x.T); u = u[:, -64:]; return u[:, w[-64:] > w[-1] * 1e-8].float()
def scores(C, same, fair):
    """C similarity, same / fair boolean matrices"""
    iu = torch.triu(fair, 1).bool(); s = (C[iu].double() * 1e5).round(); m = same[iu]; _, inv, ct = s.unique(return_inverse=True, return_counts=True); r = (ct.cumsum(0) - (ct - 1) / 2).double()[inv]                      # equal similarities share one rank
    a, b = m.sum().double(), (~m).sum().double(); auc = (r[m].sum() - a * (a + 1) / 2) / (a * b)
    F = fair.clone(); F.fill_diagonal_(False); t = C.masked_fill(~F, -9).topk(5, 1)[1]; knn = same.gather(1, t).double().mean() - ((same & F).sum(1) / F.sum(1).clamp_min(1)).double().mean(); return 100 * float(auc), 100 * float(knn)
rows = []; rec = lambda *a: rows.append(a); KM = ("joint 42", "per-layer", "whole", "random 21", "random 22", "random 23")
for g, (I, y, fair) in GR.items():
    same = ST(y[:, None] == y[None]).to(dev); fa = ST(fair | np.eye(len(I), dtype=bool)).to(dev); assert bool((fa == fa.T).all()); W = [X[i]["words"] for i in I]; B = torch.tensor([[len(a & b) / (len(a) * len(b)) ** .5 for b in W] for a in W], device=dev); rec(g, "words", "words", -1, *scores(B, same, fa), np.nan, np.nan)
    ln = Ln[I] if part == "natural" else None; K = len(set(y))
    for p, l in itertools.product(range(4), range(NL)):
        E = range(1) if p < 2 else range(len(NEXT)); hs = [H[k, I, l, p].to(dev) for k in E]                 # the sentence itself cannot see the next one
        for name, u in S.items():
            if p >= 2 and l == 0 and u is None: rec(g, POS[p], name, l, 50., 0., 50., 0.); continue
            v = []
            for h in hs:
                x = prep(h.clone(), None if u is None else u[l], ln)
                if p >= 2 and l == 0: v.append((50., 0., 50., 0.)); continue                                  # layer 0 = word + position, the same for everyone
                a = scores(cos(x), same, fa); w = scores(cos(white(x)), same, fa)[0]; ar = np.nan
                if name in KM and p != 3: z = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)).cpu().numpy(); ar = np.mean([adjusted_rand_score(y, KMeans(K, n_init=2, random_state=q).fit_predict(z)) for q in range(2)]) if h is hs[0] else np.nan
                v.append((*a, w, ar))
            v = np.array(v, float); rec(g, POS[p], name, l, *v[:, :3].mean(0), v[0, 3])
    print(g, f"{time.time() - t0:.0f}s", flush=True)
if part == "synth":                                                                    # the 4 next sentences together
    y, no = GR["structure"][1], GR["nouns"][1]; op = GR["opening"][1]; nx = np.repeat(np.arange(4), n); pick = np.array([rng.sample(range(n), n // 4) for _ in range(4)]).ravel() + np.repeat(np.arange(4), n // 4) * n; tile = lambda a: np.tile(a, 4)
    ne = lambda a: a[pick][:, None] != a[pick][None]; eq = lambda a: ST(~ne(a)).to(dev); f = lambda a: ST(a | np.eye(len(pick), dtype=bool)).to(dev); lab = dict(structure=tile(y), nouns=tile(no), opening=tile(op), next=nx)
    cases = {"mixed: next sentence": (eq(nx), f(ne(lab["structure"]) & ne(lab["nouns"]))), "mixed: structure, other next sentence": (eq(lab["structure"]), f(ne(nx) & ne(lab["nouns"]) & ne(lab["opening"])))}
    for p, l in itertools.product((2, 3), range(1, NL)):
        h = H[:, :, l, p].flatten(0, 1).to(dev)
        for name, u in S.items():
            x = prep(h.clone(), None if u is None else u[l]); T = x.pow(2).sum(); xs = x[ST(pick).to(dev)]
            for c, (s, fr) in cases.items(): rec(c, POS[p], name, l, *scores(cos(xs), s, fr), scores(cos(white(xs)), s, fr)[0], np.nan)
            for c, a in lab.items(): rec(f"variance: {c}", POS[p], name, l, float(100 * sum(x[ST(a == q).to(dev)].mean(0).pow(2).sum() * (a == q).sum() for q in np.unique(a)) / T), *[np.nan] * 3)
    for p, l in itertools.product((0, 1, 2, 3), range(NL)):                             # one next sentence fixed: share of variance
        if p >= 2 and l == 0: continue
        for name, u in S.items():
            x = prep(H[0, :, l, p].to(dev).clone(), None if u is None else u[l]); T = x.pow(2).sum()
            for c, a in (("structure", y), ("nouns", no), ("opening", op)): rec(f"variance, fixed next: {c}", POS[p], name, l, float(100 * sum(x[ST(a == q).to(dev)].mean(0).pow(2).sum() * (a == q).sum() for q in np.unique(a)) / T), *[np.nan] * 3)
w = csv.writer(open(O / f"{part}_{SD}.csv", "w")); w.writerow(("grouping", "position", "space", "layer", "auc", "knn", "auc_w", "ari")); w.writerows(rows)
torch.save(dict(text=[x["text"] for x in X], groups={g: (i, y) for g, (i, y, _) in GR.items()}, coords={(p, l): prep(H[0, :, l, q].to(dev).clone(), S["joint 42"][l]).cpu() for q, p in enumerate(POS) for l in range(NL)}), O / f"{part}_{SD}.pt"); print(f"finished {time.time() - t0:.0f}s")
