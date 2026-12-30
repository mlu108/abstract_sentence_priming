# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Is it the STRUCTURE or only the word that is primed? What follows "to" (PO: "to the nun"; infinitive: "to wear") and "is" (participle, -ing, adjective, ...).

    python continuation.py --part classic | natural | swap | steer [--smoke]

DP frames  dative "The monk throws a hat", open "The farmer gives the dog", object "The monk needs a hat", goal "The monk walks", want "The monk wants":
           1 P(to), P(determiner / pronoun);   2 the same + " to": NP start (determiner, pronoun) against infinitive (base verb, be)
AP frames  "The nun": P(is);   "The nun is": participle, -ing, adjective, determiner, preposition, to;   "The nun is hurt": P(by)
Primes     DO, PO, ACT, PAS, neutral, and controls that share the WORD only: INF "buys a hat to wear", GOAL "walks with a hat to the sailor", BYLOC "is sitting by the
           rabbit", PROG "is hurting the rabbit". classic = templates; natural = treebank sentences never used in training, matched in length; PO / DO ones have no infinitive.
swap       DO <-> PO, ACT <-> PAS part means inside the natural-text subspace / PCA / whole activation, all 12 layers, for both kinds of primes
steer      vector form 1 - form 0 of structure_vectors.py (natural sentences, inside the subspace) on neutral natural sentences
Content words of all primes of an item are left out of the sums (no word repetition). Participle = VBN + VBD tags (no past tense after "is").
"""
import argparse, json, random, time
import torch
from alllayers import Patch
from natural import DAT, SEG, corpus, fold_of
from realsix import labels, more, sentences, usable
from sentence_priming import content, stimuli, text
from specificity import ing
from steer import HERE, HOOK, NEUTRAL, Data, load_hooked_transformer_model, save, RANK
from tags import IX, lexicon, matrix
SIX = ["ACT", "PAS", "DO", "PO", "POS", "OF"]; KINDS = ["DO", "PO", "INF", "GOAL", "ACT", "PAS", "PROG", "BYLOC", "neutral"]; PAIR = {"DP": ("DO", "PO"), "AP": ("ACT", "PAS")}
GROUP = {"to": ["to"], "NP start": ["DET", "PRON"], "infinitive": ["VB", "BE"], "is": ["BE"], "participle": ["VBN", "VBD"], "-ing": ["VBG"], "adjective": ["ADJ"], "preposition": ["PREP"], "by": ["by"]}
READ = {**{f: ("to", "NP start") for f in ("dative", "open", "object", "goal", "want")}, **{f + "+to": ("NP start", "infinitive") for f in ("dative", "open", "object", "goal", "want")},
        "subject": ("is",), "is": ("participle", "-ing", "adjective", "NP start", "preposition", "to"), "participle": ("by",)}


def kinds_of(rows):
    kids = {}; [kids.setdefault(r[6], []).append(r) for r in rows]; by = {r[0]: r for r in rows}; t = set()
    for r in rows:
        w = r[2].lower()
        if w == "to" and r[3] == "PART": t.add("INF")
        if w == "to" and r[7] == "case": h = by.get(r[6]); v = by.get(h[6]) if h else None; t.add("GOAL" if h and h[7].startswith("obl") and v and v[3] == "VERB" and v[2].lower() not in DAT else "to (other)")
        if w == "by" and r[7] == "case": h = by.get(r[6]); t.add("by agent" if h and h[7] == "obl:agent" else "BYLOC")
        if r[4] == "VBG" and any(c[7] == "aux" and c[2] == "be" for c in kids.get(r[0], [])): t.add("PROG")
    return t


def natural_primes(ids, seed=0):
    fo = fold_of(corpus()); S = [(t, labels(r), kinds_of(r)) for p in ("train", "dev", "test") for d, t, r in sentences(p) if usable(t) and (p != "train" or fo[d] == 0)]; old = {t for p in ("train", "dev", "test") for _, t, _ in sentences(p)}
    S += [(t, labels(r), kinds_of(r)) for _, t, r in more() if usable(t) and t not in old and "to date" not in t]; S = list({s[0]: s for s in S}.values()); random.Random(seed).shuffle(S); G = {k: [] for k in KINDS}
    for t, l, k in S:
        n = len(ids(t)); six = (l & set(SIX)) - {"POS", "OF"}; w = k - {"PROG"}
        if n <= SEG: continue
        if "PO" in six and not six & {"DO", "PAS"} and not w - {"to (other)"}: G["PO"].append((t, n))
        elif "DO" in six and not six & {"PO", "PAS"} and not w: G["DO"].append((t, n))
        elif six == {"PAS"} and not w - {"by agent"}: G["PAS"].append((t, n))
        elif six <= {"ACT"} and len(k) == 1 and next(iter(k)) in G: G[next(iter(k))].append((t, n))
        elif six == {"ACT"} and not k: G["ACT"].append((t, n))
        elif not l and not k: G["neutral"].append((t, n))
    count = {k: len(v) for k, v in G.items()}; ref = [n for _, n in G["PO"]]; out = {}
    for k, v in G.items(): out[k] = [v.pop(min(range(len(v)), key=lambda i: abs(v[i][1] - n)))[0] for n in ref if v]
    return out, count


def classic_primes(D, X, lex):
    dp = X["DP"][2]; vs = "buys needs wants finds takes".split(); inf = "use wear sell keep clean".split(); mv = "walks runs travels rushes hurries".split(); st = "sitting standing waiting resting sleeping".split(); A = [x for x in X["AP"][2]]
    act = [x["ACT"] for x in A]
    return {"DO": [text(x["DO"]) for x in dp], "PO": [text(x["PO"]) for x in dp], "INF": [f"The {x['who']} {vs[i % 5]} a {x['what']} to {inf[(i // 5) % 5]}." for i, x in enumerate(dp)], "GOAL": [f"The {x['who']} {mv[i % 5]} with a {x['what']} to the {x['DO'][3].split()[-1]}." for i, x in enumerate(dp)],
            "ACT": [text(a) for a in act], "PAS": [text(x["PAS"]) for x in A], "PROG": [f"{a[0]} {a[1]} is {ing(a[2], lex)} {a[3]} {a[4]}." for a in act], "BYLOC": [f"{a[0]} {a[1]} is {st[i % 5]} by {a[3]} {a[4]}." for i, a in enumerate(act)],
            "neutral": [f"{s[:-1]} {e}." for s, e in zip(NEUTRAL, ["very well today", "once again now", "quite often lately", "all day long"] * 3)]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["classic", "natural", "swap", "steer"]); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); sm = a.smoke; t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); nl, d = model.cfg.n_layers, model.cfg.d_model; torch.set_grad_enabled(False); D = Data(tok, a.seed); X = stimuli(D); P = Patch(model, D.ids, dev); memo = {}
    ids = lambda t: memo[t] if t in memo else memo.setdefault(t, D.ids(t))
    lex = lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items]); M = matrix(tok, model.cfg.d_vocab_out, lex).to(dev); W = torch.stack([M[:, [IX[t] for t in g]].sum(1) for g in GROUP.values()], 1); gi = {g: i for i, g in enumerate(GROUP)}
    closed = M[:, [IX[t] for t in ("DET", "PRON", "to", "by", "BE", "PREP", "MODAL", "WH", "CONJ")]].sum(1) > .5
    out = HERE / "results_continuation" / (("smoke_" if sm else "") + f"seed{a.seed}"); out.mkdir(parents=True, exist_ok=True); primes = {"classic": classic_primes(D, X, lex)}; primes["natural"], count = natural_primes(ids)
    print("natural sentences found", count, "used", {k: len(v) for k, v in primes["natural"].items()}); [print(f"  {s:8}{k:8}", " | ".join(v[:2])) for s, G in primes.items() for k, v in G.items()]
    # items: target frames, then primes that share no content word with them
    rng = random.Random(0); dp, n = X["DP"][3], 8 if sm else 100; pp = sorted({x["pp"] for x in D.items if len(ids(" " + x["pp"])) == 1}); I = []
    for i in range(n):
        y = dp[i % len(dp)]; w, o = y["who"], y["what"]; r = y["DO"][3].split()[-1]; f = {"dative": text(y["PO"][:4])[:-1], "open": f"The {w} {y['verb']} the {r}", "object": f"The {w} {'needs wants buys has finds'.split()[i % 5]} a {o}", "goal": f"The {w} {'walks runs goes travels returns'.split()[i % 5]}", "want": f"The {w} {'wants tries hopes plans decides'.split()[i % 5]}"}
        f |= {k + "+to": v + " to" for k, v in list(f.items())}; f |= {"subject": f"The {w}", "is": f"The {w} is", "participle": f"The {w} is {pp[i % len(pp)]}"}; used = content(*f.values())
        for _ in range(1 if sm else 3):
            job = {}
            for s, G in primes.items():
                for k, v in G.items():
                    for _ in range(50):
                        t = rng.choice(v)
                        if not content(t) & used: break
                    job[s, k] = t
            ban = {q for t in job.values() for w_ in content(t) for q in (ids(" " + w_)[:1])}; I.append((i, f, job, [q for q in ban if not closed[q]]))
    item = torch.tensor([x[0] for x in I]); B = torch.ones(len(I), len(M), device=dev)
    for i, x in enumerate(I): B[i, x[3]] = 0

    def probs(ctx, frame, goal=None, U=None):
        """goal: function job index -> [layers, tokens of the context, d] or None -> P of every group at the end [jobs, groups]"""
        res = []
        for b in range(0, len(I), 256):
            J = range(b, min(b + 256, len(I))); Q = [ids(ctx[i]) for i in J]; T = [q + ids(" " + I[i][1][frame]) for q, i in zip(Q, J)]; L = max(map(len, T)); lc = max(map(len, Q)); x = torch.zeros(len(T), L, dtype=torch.long, device=dev); keep = {}
            for m, t in enumerate(T): x[m, :len(t)] = torch.tensor(t, device=dev)
            hooks = [(f"blocks.{nl - 1}.hook_resid_post", lambda h, hook: keep.__setitem__(0, h[torch.arange(len(T)), [len(t) - 1 for t in T]]))]
            if goal is not None:
                mask = torch.zeros(len(T), lc, 1, device=dev); g = torch.zeros(nl, len(T), lc, d, device=dev)
                for m, (i, q) in enumerate(zip(J, Q)): mask[m, 1:len(q)] = 1; g[:, m, :len(q)] = goal(i)
                def hk(l):
                    def f(h, hook): h = h.clone(); e = mask * (g[l] - h[:, :lc]); h[:, :lc] += e if U is None else e @ U[l] @ U[l].T; return h
                    return f
                hooks += [(HOOK(l), hk(l)) for l in range(nl)]
            model.run_with_hooks(x, return_type=None, fwd_hooks=hooks); p = torch.softmax((model.ln_final(keep[0][:, None])[:, 0] @ model.W_U + model.b_U).float(), -1) * B[b:b + len(T)]; res.append((p @ W).cpu())
        return torch.cat(res)
    R = {}; fam = {"DP": [f for f in READ if f not in ("subject", "is", "participle")], "AP": ["subject", "is", "participle"]}
    def run(name, ctx, frames, **k):
        for f in frames: R[(*name, f)] = probs(ctx, f, **k)
    ctx = lambda s, k: [x[2][s, k] for x in I]
    # test: probabilities at the end of one sequence alone = in the batch
    q = ids(ctx("natural", "PO")[0]) + ids(" " + I[0][1]["dative+to"]); p = torch.softmax(model(torch.tensor([q], device=dev))[0, -1].float(), -1); assert torch.allclose((p * B[0] @ W).cpu(), probs(ctx("natural", "PO"), "dative+to")[0], atol=2e-3)
    if a.part in primes:
        for k in KINDS: run((a.part, "prime", k), ctx(a.part, k), READ)
    else:
        U = {"natural": torch.stack([torch.load(HERE / f"results_sweep/layer{l}_natural_seed{a.seed}/trained.pt")["U"]["natural"] for l in range(nl)]).to(dev)}
        if a.part == "steer":
            V = torch.load(HERE / f"results_structure_vectors/seed{a.seed}/vectors.pt")["natural"].float().to(dev); C = ctx("natural", "neutral"); clean = {}; run(("natural", "steer 0", "neutral"), C, READ)
            for t in set(C): z = {}; model.run_with_hooks(torch.tensor([ids(t)], device=dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(nl)]); clean[t] = torch.stack([z[l] for l in range(nl)])
            for s in (1, 2, 4):
                for F, pr in PAIR.items():
                    for k in pr: run(("natural", f"steer {s}", k), C, fam[F], goal=lambda i: clean[C[i]] + s * V[SIX.index(k)][:, P.ctx(C[i])[1]], U=U["natural"])
        else:
            U["PCA"] = pca(P, ids, sm); U["whole activation"] = None; val = {}
            for s in primes:
                for F, pr in PAIR.items():
                    for k, o in (pr, pr[::-1]):
                        C, O = ctx(s, k), ctx(s, o); O = O[1:] + O[:1]; run((s, "clean", k), C, fam[F])                                         # donor: another item's prime with the other structure
                        for u, m in U.items(): run((s, "swap " + u, k), C, fam[F], goal=lambda i: P.ctx(O[i])[2][:, P.ctx(C[i])[1]], U=m)
    torch.save(dict(R=R, item=item, groups=list(GROUP), primes=primes, count=count), out / f"{a.part}.pt"); print(f"saved {out / a.part}.pt  {time.time() - t0:.0f}s")


def pca(P, ids, sm):
    C = corpus(); fo = fold_of(C); docs = sorted({c[0] for c in C}); random.Random(0).shuffle(docs); val = set(docs[len(docs) // 10:len(docs) // 5]); src = [q for q in (ids(x[1]) for x, z in zip(C, C[1:]) if x[0] == z[0] and x[2] and z[2] and fo[x[0]] == 1 and x[0] not in val) if len(q) > SEG][:200 if sm else None]
    mu = torch.stack([P.ctx(q)[3] for q in src], 1); return torch.linalg.svd(mu - mu.mean(1, keepdim=True), full_matrices=False)[2][:, :RANK].transpose(1, 2)


if __name__ == "__main__": main()
