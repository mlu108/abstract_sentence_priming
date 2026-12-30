# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Is a direction construction-specific? No training: the saved directions of tunnel.py (AP r1, DP r1) and two_tracks.py (B) are tested.

    python specificity.py --layer 6 [--smoke]

1 STRUCTURES COMPETE  the same steering is scored on complete next sentences of many structures. Score = change of the log-probability of the whole
  tag sequence (and of the words) after the subject (AP) or after the first object (DP). Specific = the target rises more than EVERY competitor.
2 TOP PREDICTION      tag probabilities at each choice point and how often the target tag is the largest; greedy next sentences.
3 REVERSE             where do contexts of each structure lie on the direction (0 = ACT / DO, 100 = PAS / PO), and what do they prime?
Settings: ctx = vector on a neutral context; swap = direction swapped between real primes; write = vector on the sentence itself, from the subject's end on.
Test verbs and subjects are unseen in training. CIs: bootstrap over target verbs. Real primes show what a specific effect of natural size looks like.
"""
import argparse, json, random, re, statistics as st, time
from collections import Counter, defaultdict
import torch
from steer import BE_ANY, HERE, HOOK, NEUTRAL, Data, load_hooked_transformer_model, save
from seq_items import OTHER_PARTICIPLES
from tags import IX, TAGS, lexicon, matrix
from tunnel import Tunnel
ADJ = "happy tall old sad ready angry young sick".split(); INTR = "sleeps waits sits stands works rests".split()
SAME = {"passive (was)", "passive (no by)"}                              # same construction, so not competitors
TARGET = {"AP": "passive", "DP": "PO (to)"}


def ing(s, lex):
    b = s[:-3] + "y" if s.endswith("ies") else s[:-2] if re.search(r"(ss|sh|ch|x|zz)es$", s) else s[:-1]
    c = [b[:-1] + "ing"] if b.endswith("e") and not b.endswith("ee") else [b + "ing", b + b[-1] + "ing"]
    best = max(c, key=lambda w: lex[w]["VBG"] if w in lex else 0)
    if len(c) == 2 and not any(w in lex for w in c): best = c[1] if re.fullmatch(r"[^aeiou]*[aeiou][^aeiouwxy]", b) else c[0]
    return best


def ap_structs(x, k, lex):
    """structure -> (words after the subject, their tags)"""
    o, s, p = x["ACT"].rstrip(".").split()[-1], x["s"], x["pp"]; D = ["DET", "NOUN", "PUNCT"]; f = lambda t, g: ((t + " .").split(), g)
    return {"passive": f(f"is {p} by the {o}", ["BE", "VBN", "by", *D]), "passive (was)": f(f"was {p} by the {o}", ["BE", "VBN", "by", *D]), "passive (no by)": f(f"is {p}", ["BE", "VBN", "PUNCT"]),
            "progressive": f(f"is {ing(s, lex)} the {o}", ["BE", "VBG", *D]), "adjective": f(f"is {ADJ[k % len(ADJ)]}", ["BE", "ADJ", "PUNCT"]), "is + place": f(f"is near the {o}", ["BE", "PREP", *D]),
            "locative by": f(f"{INTR[k % len(INTR)]} by the {o}", ["VBZ", "by", *D]), "active": f(f"{s} the {o}", ["VBZ", *D]), "intransitive": f(INTR[k % len(INTR)], ["VBZ", "PUNCT"]), "made-up order": f(f"{p} is by the {o}", ["VBN", "BE", "by", *D])}


def dp_structs(y):
    r, t = y["PO"][6:], y["DO"][5:]; r = ["the", r[-1]]; t = ["a", t[-1]]; D = ["DET", "NOUN", "PUNCT"]; f = lambda w, g: ([*w, "."], g)
    return {"PO (to)": f(["to", *r], ["to", *D]), "DO": f(t, D), "for": f(["for", *r], ["PREP", *D]), "near": f(["near", *r], ["PREP", *D]), "by": f(["by", *r], ["by", *D]), "with": f(["with", *t], ["PREP", *D]), "and": f(["and", *r], ["CONJ", *D]), "end": f([], ["PUNCT"])}


class Spec:
    def __init__(self, T): self.T, self.D, self.m, self.dev = T, T.D, T.m, T.dev

    def enc(self, ctx, start, words):
        """token ids, end of context, last token of the start, [(position, token, word index)]"""
        q = list(ctx)
        for i, w in enumerate(start): q += self.D.ids(w if not q else " " + w)
        s = len(q) - 1; sc = []
        for k, w in enumerate(words):
            for j, t in enumerate(self.D.ids("." if w == "." else " " + w)): sc.append((len(q) - 1, t, k, j == 0)); q.append(t)
        return q, s, sc

    def hooks(self, rows, L, how):
        """rows: [(ctx ids, roles, donor or None, last start token)]"""
        kind, v = how; m = torch.zeros(len(rows), L, 1, device=self.dev)
        if kind == "none": return []
        if kind == "swap":
            S = torch.zeros(len(rows), L, self.m.cfg.d_model, device=self.dev)
            for i, (_, r, z, _) in enumerate(rows): S[i, :len(r)] = z[r]; m[i, :len(r)] = 1
            return [(HOOK(self.T.l), lambda h, hook: h + m * ((S - h) @ v @ v.T))]
        for i, (c, _, _, s) in enumerate(rows):
            if kind == "ctx": m[i, 1:len(c)] = 1
            else: m[i, s:] = 1
        return [(HOOK(self.T.l), lambda h, hook: h + m * v)]

    @torch.no_grad()
    def score(self, jobs, how, bs=256):
        """jobs: [((ctx, roles, donor), start words, words, gold tags)] -> [(sum log P(tag), sum log P(word), tag distributions [k, tags], top token per word)]"""
        out = []
        for b in range(0, len(jobs), bs):
            J = jobs[b:b + bs]; E = [self.enc(c[0], s, w) for c, s, w, _ in J]; L = max(len(q) for q, _, _ in E); x = torch.zeros(len(J), L, dtype=torch.long, device=self.dev)
            for i, (q, _, _) in enumerate(E): x[i, :len(q)] = torch.tensor(q, device=self.dev)
            h = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=self.hooks([(*c, e[1]) for (c, *_), e in zip(J, E)], L, how))
            i = [n for n, e in enumerate(E) for _ in e[2]]; pos, tok, _, first = map(list, zip(*[a for e in E for a in e[2]]))
            lp = torch.log_softmax(h[i, pos].float(), -1); w = lp[range(len(tok)), tok]; f = torch.tensor(first, device=self.dev); q = lp[f].exp() @ self.T.M; top = lp[f].argmax(-1); q = (q / q.sum(-1, keepdim=True)).cpu(); w = w.cpu(); top = top.tolist(); a = c = 0
            for (_, _, ws, g), e in zip(J, E):
                n = len(ws); out.append((float(q[range(c, c + n), [IX[t] for t in g]].clamp_min(1e-9).log().sum()), float(w[a:a + len(e[2])].sum()), q[c:c + n], top[c:c + n])); a += len(e[2]); c += n
        return out

    @torch.no_grad()
    def greedy(self, rows, how, new=8):
        """rows: [((ctx, roles, donor), start words)]"""
        E = [self.enc(c[0], s, [])[:2] for c, s in rows]; seqs = [list(q) for q, _ in E]
        for _ in range(new):
            L = max(map(len, seqs)); x = torch.zeros(len(seqs), L, dtype=torch.long, device=self.dev)
            for i, q in enumerate(seqs): x[i, :len(q)] = torch.tensor(q, device=self.dev)
            h = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=self.hooks([(*c, e[1]) for (c, _), e in zip(rows, E)], L, how))[range(len(seqs)), [len(q) - 1 for q in seqs]]
            for q, t in zip(seqs, h.argmax(-1).tolist()): q.append(t)
        return [self.D.tok.decode(q[e[1] + 1:]).replace("\n", " / ") for q, e in zip(seqs, E)]


def margin(D, target, verbs, rng, n=1000):
    """D: {structure: change per draw}. target's change minus the best competitor's; CI over verbs"""
    comp = [k for k in D if k != target and k not in SAME]; by = defaultdict(list)
    for i, v in enumerate(verbs): by[v].append(i)
    f = lambda ix: (lambda m: (st.fmean(D[target][i] for i in ix) - max(m.values()), max(m, key=m.get)))({k: st.fmean(D[k][i] for i in ix) for k in comp})
    V = list(by); b = sorted(f([i for v in rng.choices(V, k=len(V)) for i in by[v]])[0] for _ in range(n)); m, w = f(range(len(verbs))); return m, b[int(.025 * n)], b[int(.975 * n)], w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=6); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d = model.cfg.d_model
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}; D.never_verbs = D.one(sorted(D.held))
    lex = lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items]); T = Tunnel(model, D, a.layer, dev, matrix(tok, model.cfg.d_vocab_out, lex), a.seed); S = Spec(T); rng = random.Random(0)
    run = f"layer{a.layer}_seed{a.seed}"; U = {k: v.to(dev) for k, v in torch.load(HERE / f"results_tunnel/{run}/directions.pt").items()}; B = {k: (v / v.norm()).to(dev) for k, v in torch.load(HERE / f"results_two_tracks/{run}/B.pt").items()}; b1 = json.load(open(HERE / f"results_two_tracks/{run}/cross.json"))["size_1x"]
    out = HERE / "results_specificity" / (("smoke_" if a.smoke else "") + run); out.mkdir(parents=True, exist_ok=True)
    size = {f: float((T.diff[f] @ U[f"{f} r1"])[0]) for f in ("AP", "DP")}; assert min(size.values()) > 0, size; g = torch.Generator().manual_seed(7); R = [torch.randn(d, 1, generator=g).to(dev) for _ in range(3)]; R = [r / r.norm() for r in R]

    # draws: everything random is fixed here, so conditions are paired
    n = 6 if a.smoke else 108; te = D.split["test"]; dp, ty = T.P["DP"]["test"], T.Y["DP"]["test"]; W = []
    for i in range(n):
        y = te[i % len(te)]; o = [x for x in te if x["pp"] != y["pp"]]; x = rng.choice(o); z = rng.choice([q for q in o if q["pp"] != x["pp"]]); dx = rng.choice(dp); W.append(dict(y=y, x=x, z=z, dx=dx, dz=rng.choice([q for q in dp if q is not dx]), ty=ty[i % len(ty)], subj=D.new_subj[i % len(D.new_subj)].split(), neu=NEUTRAL[i % len(NEUTRAL)], k=i))
    prog = sorted({(x["s"], ing(x["s"], lex)) for x in te}); print("progressives:", ", ".join(f"{p}>{q}" for p, q in prog))
    P = lambda t: (*T.plain(t), None)
    def ctx(w, kind):
        x, o, sj, k = w["x"], w["x"]["ACT"].rstrip(".").split()[-1], w["x"]["subj"], w["k"]
        if kind == "neutral": return P(w["neu"])
        if kind == "nothing": return [], [], None
        if kind in ("ACT", "PAS"): return (*T.roles(x, kind), T.source(w["z"], "PAS" if kind == "ACT" else "ACT"))
        if kind in ("DO", "PO"): return (*T.roles(w["dx"], kind), T.source(w["dz"], "PO" if kind == "DO" else "DO"))
        if kind in ("PO for", "PO near"): return P(re.sub(r" to ", f" {kind[3:]} ", w["dx"]["PO"]))
        if kind == "motion to": return P(f"{sj} walks to the {o}.")
        if kind == "passive (gets)": return P(f"{sj} gets {x['pp']} by the {o}.")
        return P(f"{sj} " + " ".join(ap_structs(x, k, lex)[kind][0][:-1]) + ".")
    fam = {"AP": [(w["subj"], ap_structs(w["y"], w["k"], lex), w["y"]["pp"]) for w in W], "DP": [(w["ty"]["DO"][:5], dp_structs(w["ty"]), w["ty"]["verb"]) for w in W]}; NM = {f: list(fam[f][0][1]) for f in fam}

    # conditions: name -> (context, how, baseline)
    none = ("none", None); C = {"neutral": ("neutral", none, None), "nothing": ("nothing", none, None)}
    for k in ("ACT", "PAS", "DO", "PO"): C[k] = (k, none, None)
    for f, (hi, lo) in dict(AP=("PAS", "ACT"), DP=("PO", "DO")).items():
        C[f"real {hi} vs {lo}"] = (hi, none, lo); C[f"{lo} swapped to {hi} ({f} r1)"] = (lo, ("swap", U[f"{f} r1"]), lo); C[f"{lo} swapped, random"] = (lo, ("swap", U["random r1"]), lo); C[f"{lo} swapped, all"] = (lo, ("swap", torch.eye(d, device=dev)), lo)
        for m in (1, 2, 4): C[f"ctx {f} to {hi} {m}x"] = ("neutral", ("ctx", m * size[f] * U[f"{f} r1"][:, 0]), "neutral")
        C[f"ctx {f} to {lo} 2x"] = ("neutral", ("ctx", -2 * size[f] * U[f"{f} r1"][:, 0]), "neutral")
        C[f"real {hi} vs neutral"] = (hi, none, "neutral")
    for j, r in enumerate(R): C[f"ctx random{j + 1} 2x"] = ("neutral", ("ctx", 2 * size["AP"] * r[:, 0]), "neutral")
    for m in (1, 2, 4): C[f"write B {m}x"] = ("nothing", ("write", m * b1 * B["PAS"]), "nothing")
    C["write B-ACT 4x"] = ("nothing", ("write", 4 * b1 * B["ACT"]), "nothing"); C["write B-made-up 4x"] = ("nothing", ("write", 4 * b1 * B["FAKE"]), "nothing"); C["write AP r1 4x"] = ("nothing", ("write", 4 * b1 * U["AP r1"][:, 0]), "nothing")
    for j, r in enumerate(R): C[f"write random{j + 1} 4x"] = ("nothing", ("write", 4 * b1 * r[:, 0]), "nothing")
    KS = ["active", "passive", "passive (was)", "passive (gets)", "passive (no by)", "progressive", "adjective", "is + place", "locative by", "made-up order", "motion to", "DO", "PO", "PO for", "PO near"]
    for k in KS: C[f"prime: {k}"] = (k, none, "neutral")

    # checks: zero vector changes nothing; the context hook leaves the next sentence alone; donor = itself changes nothing
    w = W[0]; J = [(ctx(w, "ACT"), w["subj"], *ap_structs(w["y"], 0, lex)["passive"])]; q0 = S.score(J, none)[0]; same = lambda q: abs(q[0] - q0[0]) < 1e-2 and abs(q[1] - q0[1]) < 1e-2
    assert same(S.score(J, ("ctx", torch.zeros(d, device=dev)))[0]) and same(S.score(J, ("swap", torch.zeros(d, 1, device=dev)))[0]) and not same(S.score(J, ("swap", torch.eye(d, device=dev)))[0])
    assert all(len(ws) == len(gs) for F in fam.values() for _, Z, _ in F for ws, gs in Z.values()); print("checks ok")

    res = {}; base_cache = {}
    for nm, (c, how, _) in C.items():
        key = c if how is none else nm
        if key not in base_cache:
            jobs, at = [], []
            for f, F in fam.items():
                for i, (s, Z, _) in enumerate(F):
                    cc = ctx(W[i], c)
                    for k, (ws, gs) in Z.items(): jobs.append((cc, s, ws, gs)); at.append((f, k, i))
            base_cache[key] = dict(zip(at, S.score(jobs, how)))
        res[nm] = base_cache[key]
    print(f"scored {len(C)} conditions {time.time() - t0:.0f}s", flush=True)

    rows, marg = [], []; ch = {}; r2 = random.Random(1)
    for nm, (_, _, b) in C.items():
        if b is None: continue
        for f in fam:
            for u, lab in ((0, "tags"), (1, "words")):
                X = {k: [res[nm][f, k, i][u] - res[b][f, k, i][u] for i in range(n)] for k in NM[f]}; ch[nm, f, lab] = {k: st.fmean(v) for k, v in X.items()}
                rows += [dict(condition=nm, family=f, measure=lab, structure=k, change=v) for k, v in ch[nm, f, lab].items()]
                m, lo, hi, best = margin(X, TARGET[f], [F[2] for F in fam[f]], r2, 50 if a.smoke else 1000); marg.append(dict(condition=nm, family=f, measure=lab, margin=m, lo=lo, hi=hi, best_competitor=best))
    PT = [("AP", "passive", 0, "BE", "after The X"), ("AP", "passive", 1, "VBN", "after The X is"), ("AP", "passive", 2, "by", "after The X is <pp>"), ("DP", "PO (to)", 0, "to", "after V the N")]; top = []
    for nm in C:
        for f, k, p, t, lab in PT:
            Q = torch.stack([res[nm][f, k, i][2][p] for i in range(n)]); m = Q.mean(0); wd = Counter(D.tok.decode([res[nm][f, k, i][3][p]]).strip() for i in range(n)); top.append(dict(condition=nm, point=lab, target=t, p_target=float(m[IX[t]]), top1_tag=float((Q.argmax(1) == IX[t]).float().mean()), ranking=" ".join(f"{TAGS[j]} {100 * float(m[j]):.0f}" for j in m.argsort(descending=True)[:5].tolist()), top_words=" ".join(f"{x}:{c}" for x, c in wd.most_common(4)), **{f"p_{g}": float(m[IX[g]]) for g in TAGS}))
    pp = "|".join(sorted({x["pp"] for x in D.items} | set(OTHER_PARTICIPLES))); PS = re.compile(rf"\b{BE_ANY} (?:\w+ly )?(?:{pp}|\w+ed)\b"); PG = re.compile(rf"\b{BE_ANY} (?:\w+ly )?\w+ing\b"); gr = []
    for nm, (c, how, _) in C.items():
        if nm.startswith("prime:") or "vs" in nm: continue
        for i, t in enumerate(S.greedy([(ctx(w, c), w["subj"]) for w in W], how)): gr.append(dict(condition=nm, passive=int(bool(PS.search(t.split(".")[0]))), progressive=int(bool(PG.search(t.split(".")[0]))), text=" ".join(W[i]["subj"]) + t))
    val = {}
    for k in KS:
        z = []
        for w in W:
            h = {}; model.run_with_hooks(torch.tensor([ctx(w, k)[0]], device=dev), return_type=None, stop_at_layer=a.layer + 1, fwd_hooks=[(HOOK(a.layer), lambda q, hook: h.__setitem__(0, q[0].clone()))]); z.append(torch.stack([h[0][2:].mean(0), h[0][-1]]))
        z = torch.stack(z).mean(0); val[k] = {(f, e): float((z[j] @ U[f"{f} r1"])[0]) for f in ("AP", "DP") for j, e in enumerate(("mean", "end"))}
    pos = lambda k, f, e: 100 * (val[k][f, e] - val[lo_[f]][f, e]) / (val[hi_[f]][f, e] - val[lo_[f]][f, e]); lo_, hi_ = dict(AP="active", DP="DO"), dict(AP="passive", DP="PO")
    for nm, r in (("changes", rows), ("margins", marg), ("top", top), ("greedy", gr), ("positions", [dict(context=k, direction=f, where=e, position=pos(k, f, e)) for k in KS for f in ("AP", "DP") for e in ("mean", "end")])): save(out / f"{nm}.csv", r)

    print(f"\n=== layer {a.layer}; 1x: AP {size['AP']:.1f}, DP {size['DP']:.1f}, B {b1:.1f}"); MG = {(r["condition"], r["family"], r["measure"]): r for r in marg}
    for f in fam:
        print(f"\n[{f}] CHANGE in log P(whole tag sequence); margin = target - best competitor [95% CI] (margin on words)\n{'':31}" + "".join(f"{k[:11]:>12}" for k in NM[f]))
        for nm, (_, _, b) in C.items():
            if b is None or nm.startswith("prime:"): continue
            q = MG[nm, f, "tags"]; print(f"{nm:31}" + "".join(f"{v:+12.2f}" for v in ch[nm, f, "tags"].values()) + f"   {q['margin']:+.2f} [{q['lo']:+.2f}, {q['hi']:+.2f}] vs {q['best_competitor']} ({MG[nm, f, 'words']['margin']:+.2f})")
    print("\nTOP PREDICTION: P(target tag) %, how often it is the top tag %, ranking, top words")
    for lab in dict.fromkeys(r["point"] for r in top):
        print(f"-- {lab}")
        for r in top:
            if r["point"] == lab and not r["condition"].startswith("prime:") and "vs" not in r["condition"] and not re.search("random[23]", r["condition"]): print(f"  {r['condition']:31}{r['target']:>4} {100 * r['p_target']:3.0f}  top {100 * r['top1_tag']:3.0f} | {r['ranking']:52} | {r['top_words']}")
    print("\nGREEDY next sentence after The X: % passive / % progressive"); print("; ".join(f"{k} {100 * st.fmean(r['passive'] for r in gr if r['condition'] == k):.0f}/{100 * st.fmean(r['progressive'] for r in gr if r['condition'] == k):.0f}" for k in dict.fromkeys(r["condition"] for r in gr)))
    print("\nREVERSE: position on the direction, 0 = ACT (DO), 100 = PAS (PO); mean over tokens / at the period; then what this context primes (change vs neutral, tags)")
    for k in KS: print(f"  {k:17}AP {pos(k, 'AP', 'mean'):5.0f} /{pos(k, 'AP', 'end'):5.0f}   DP {pos(k, 'DP', 'mean'):5.0f} /{pos(k, 'DP', 'end'):5.0f}   passive {ch['prime: ' + k, 'AP', 'tags']['passive']:+.2f}  progressive {ch['prime: ' + k, 'AP', 'tags']['progressive']:+.2f}  adjective {ch['prime: ' + k, 'AP', 'tags']['adjective']:+.2f}  active {ch['prime: ' + k, 'AP', 'tags']['active']:+.2f} | PO {ch['prime: ' + k, 'DP', 'tags']['PO (to)']:+.2f}  DO {ch['prime: ' + k, 'DP', 'tags']['DO']:+.2f}")
    print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
