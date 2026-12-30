# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Hypothesis 3: is steering specific to the structure, or to what structures share? 21 structures that share function words, morphology, phrase skeleton or voice.

    python inventory.py --sub natural|"natural, joint"|PCA|outside|"whole activation"|prime --source classic|natural [--smoke]        python inventory.py --list

Vector of structure s = mean(s) - mean over all structures (per layer and sentence part), kept inside the subspace, added at 2x to a real neutral sentence. classic = from template
sentences (other nouns and verbs than the targets); natural = from unseen treebank sentences whose MAIN clause has the structure. prime = a sentence of s as the context instead.
Score: change of log P of a complete target of EVERY structure after the same subject -> matrix [vector s, target s', item]. Analysis: plot_inventory.py.
"""
import argparse, random, time
from collections import Counter
import torch
from alllayers import Patch
from natural import DAT, SEG, corpus, fold_of
from realsix import labels, more, sentences, usable
from steer import HERE, HOOK, Data, load_hooked_transformer_model
from continuation import pca
# half 0 builds the vectors, half 1 the targets
N1 = ("nun monk sailor doctor teacher farmer soldier singer painter robber".split(), "nurse pirate cowboy dancer lawyer waiter boxer clown baker pilot".split())
TH = ("hat book ball cup ring".split(), "coat letter box plate key".split()); PL = (("church", "table"), ("river", "shelf"), ("school", "chair")), (("station", "floor"), ("market", "desk"), ("castle", "bed"))
TR = [("chases", "chased", "chasing"), ("follows", "followed", "following"), ("pushes", "pushed", "pushing"), ("kisses", "kissed", "kissing"), ("helps", "helped", "helping")], [("hurts", "hurt", "hurting"), ("attacks", "attacked", "attacking"), ("pulls", "pulled", "pulling"), ("kicks", "kicked", "kicking"), ("saves", "saved", "saving")]
V = {k: tuple(z.split() for z in v) for k, v in dict(dat=("gives hands sells", "sends throws offers"), ben=("buys makes", "builds finds"), mot=("carries drags", "takes moves"), loc=("puts drops", "leaves places"), inf=("buys needs", "finds takes"), use=("wear sell", "use keep"), ctl=("asks tells", "orders forces"), say=("says thinks", "knows believes"), see=("sees likes", "meets loves"), itr=("sleeps waits", "works laughs"), itb=("sleep wait", "work laugh"), sit=("sitting waiting", "standing sleeping"), adj=("happy tall", "angry old")).items()}
NAMES = ["active", "passive", "short passive", "get-passive", "progressive", "perfect", "adjective", "is + place", "by-locative", "DO", "PO", "for-dative", "goal", "V NP PP (on)", "infinitive", "object control", "that-clause", "relative", "of-genitive", "'s-genitive", "intransitive"]


def template(s, h, i):
    r = random.Random(1000 * h + i); a, b = r.sample(N1[h], 2); o = r.choice(TH[h]); (go, on) = r.choice(PL[h]); f, p, g = r.choice(TR[h]); v = {k: r.choice(z[h]) for k, z in V.items()}
    return f"The {a}", {"active": f"{f} the {b}", "passive": f"is {p} by the {b}", "short passive": f"is {p} once again", "get-passive": f"gets {p} by the {b}", "progressive": f"is {g} the {b}", "perfect": f"has {p} the {b}", "adjective": f"is very {v['adj']} again", "is + place": f"is in the {go} again",
        "by-locative": f"is {v['sit']} by the {b}", "DO": f"{v['dat']} the {b} a {o}", "PO": f"{v['dat']} a {o} to the {b}", "for-dative": f"{v['ben']} a {o} for the {b}", "goal": f"{v['mot']} a {o} to the {go}", "V NP PP (on)": f"{v['loc']} a {o} on the {on}", "infinitive": f"{v['inf']} a {o} to {v['use']}", "object control": f"{v['ctl']} the {b} to {v['itb']}",
        "that-clause": f"{v['say']} that the {b} {v['itr']}", "relative": f"{v['see']} the {b} who {v['itr']}", "of-genitive": f"{v['see']} the {o} of the {b}", "'s-genitive": f"{v['see']} the {b}'s {o}", "intransitive": f"{v['itr']} very well again"}[s] + "."


def main_clause(rows):
    """structure of the main clause, or None if there is none or more than one fits"""
    kids = {}; [kids.setdefault(r[6], []).append(r) for r in rows]; k = lambda r: kids.get(r[0], []); root = next((r for r in rows if r[7] == "root"), None)
    if root is None or any(r[2] in ("not", "?") or r[1] == "?" for r in k(root)): return None
    rel = {}; [rel.setdefault(c[7], []).append(c) for c in k(root)]; case = lambda r: {c[2].lower() for c in k(r) if c[7] == "case"}; aux = {c[2] for c in rel.get("aux", [])}; mark = lambda r: {c[2].lower() for c in k(r) if c[7] == "mark"}
    if any(x in rel for x in ("conj", "parataxis")) or not any(x.startswith("nsubj") for x in rel): return None
    if "cop" in rel: return "adjective" if root[3] == "ADJ" and not {"ccomp", "xcomp", "csubj", "advcl"} & set(rel) else "is + place" if case(root) & {"in", "at", "on"} else None
    if root[3] != "VERB": return None
    if "aux:pass" in rel: be = rel["aux:pass"][0][2]; return ("passive" if "obl:agent" in rel else "short passive") if be == "be" else "get-passive" if be == "get" else None
    obl = [w for x, v in rel.items() if x.startswith("obl") for c in v for w in case(c)]; obj = rel.get("obj", [None])[0]; f = set()
    if "iobj" in rel and obj: f.add("DO")
    if obj and "to" in obl and root[2].lower() in DAT: f.add("PO")
    if "to" in obl and root[2].lower() not in DAT: f.add("goal")
    if obj and "for" in obl: f.add("for-dative")
    if obj and set(obl) & {"on", "in", "into", "at", "onto"}: f.add("V NP PP (on)")
    if "by" in obl: f.add("by-locative")
    if any("to" in mark(c) for c in rel.get("advcl", [])): f.add("infinitive")
    if obj and any("to" in mark(c) for c in rel.get("xcomp", [])): f.add("object control")
    if any("that" in mark(c) for c in rel.get("ccomp", [])): f.add("that-clause")
    if obj and any(c[7] == "acl:relcl" for c in k(obj)): f.add("relative")
    if obj and any(c[7] == "nmod" and "of" in case(c) for c in k(obj)): f.add("of-genitive")
    if obj and any(c[7] == "nmod:poss" and case(c) for c in k(obj)): f.add("'s-genitive")
    if not f and "be" in aux and root[4] == "VBG" and obj: f.add("progressive")
    if not f and "have" in aux and root[4] == "VBN" and obj: f.add("perfect")
    if not f and not {"ccomp", "xcomp", "advcl"} & set(rel) and not aux: f.add("active" if obj else "intransitive")
    return next(iter(f)) if len(f) == 1 else None


def natural_sentences(ids, cap=100):
    fo = fold_of(corpus()); S = [(t, r) for p in ("train", "dev", "test") for d, t, r in sentences(p) if usable(t) and (p != "train" or fo[d] == 0)]; old = {t for p in ("train", "dev", "test") for _, t, _ in sentences(p)}; S += [(t, r) for _, t, r in more() if usable(t) and t not in old]
    S = list({t: (t, r) for t, r in S}.values()); random.Random(0).shuffle(S); G = {s: [] for s in NAMES}; neu = []
    for t, r in S:
        n = len(ids(t)); s = main_clause(r)
        if not 7 <= n <= 26: continue
        if s: G[s].append((t, n))
        elif not labels(r): neu.append(t)
    count = {s: len(v) for s, v in G.items()}; r = random.Random(1); goal = [r.choice([n for _, n in G["PO"] + G["DO"]]) for _ in range(cap)]; out = {}
    for s, v in G.items(): out[s] = [v.pop(min(range(len(v)), key=lambda i: abs(v[i][1] - n)))[0] for n in goal if v]
    return {s: v for s, v in out.items() if len(v) >= 25}, count, neu


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sub", default="natural"); ap.add_argument("--source", default="classic"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--strength", type=float, default=2); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--list", action="store_true"); a = ap.parse_args(); sm = a.smoke; t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d, nl = model.cfg.d_model, model.cfg.n_layers; torch.set_grad_enabled(False); D = Data(tok, a.seed); memo = {}; ids = lambda t: memo[t] if t in memo else memo.setdefault(t, D.ids(t)); P = Patch(model, ids, dev)
    nat, count, neu = natural_sentences(ids); src = {"natural": nat, "classic": {s: [" ".join(template(s, 0, i)) for i in range(100)] for s in NAMES}}[a.source]; names = [s for s in NAMES if s in src]
    if a.list: print(count); [print(f"{s:16}", " | ".join(nat.get(s, ["-"])[:3]), " || ", " ".join(template(s, 1, 0))) for s in NAMES]; return
    U = torch.stack([torch.load(HERE / f"results_sweep/layer{l}_natural_seed{a.seed}/trained.pt")["U"]["natural"] for l in range(nl)]).to(dev)
    if a.sub == "natural, joint": U = torch.load(HERE / f"results_alllayers/train_natural_r32_seed{a.seed}/trained.pt")["U"]["natural"].to(dev)
    if a.sub == "PCA": U = pca(P, ids, sm); P.memo.clear()
    inside = {"whole activation": lambda e, l: e, "outside": lambda e, l: e - e @ U[l] @ U[l].T}.get(a.sub, lambda e, l: e @ U[l] @ U[l].T)
    m = torch.stack([torch.stack([P.ctx(t)[2] for t in src[s][:10 if sm else None]]).mean(0) for s in names]); v = m - m.mean(0); v[:, :, 0] = 0; v = torch.stack([inside(v[:, l], l) for l in range(nl)], 1); P.memo.clear()
    n = 4 if sm else 60; r = random.Random(2); C = r.sample(neu, n); T = [template(NAMES[0], 1, i)[0] for i in range(n)]; TG = [[template(s, 1, i)[1] for s in NAMES] for i in range(n)]; clean = {}
    for t in C: z = {}; model.run_with_hooks(torch.tensor([ids(t)], device=dev), return_type=None, fwd_hooks=[(HOOK(l), lambda h, hook, l=l: z.__setitem__(l, h[0].clone())) for l in range(nl)]); clean[t] = torch.stack([z[l] for l in range(nl)])
    def score(ctx, vec=None):
        J = [(ids(c), ids(" " + s), ids(" " + w), c) for c, s, W in zip(ctx, T, TG) for w in W]; out = []
        for b in range(0, len(J), 256):
            B = J[b:b + 256]; L = max(len(x) + len(s) + len(w) for x, s, w, _ in B); lc = max(len(x) for x, *_ in B); x = torch.zeros(len(B), L, dtype=torch.long, device=dev); tm = torch.zeros(len(B), L - 1, device=dev); hooks = []
            for i, (c, s, w, _) in enumerate(B): q = c + s + w; x[i, :len(q)] = torch.tensor(q, device=dev); tm[i, len(c) + len(s) - 1:len(q) - 1] = 1
            if vec is not None:
                mask = torch.zeros(len(B), lc, 1, device=dev); g = torch.zeros(nl, len(B), lc, d, device=dev)
                for i, (c, _, _, t) in enumerate(B): mask[i, 1:len(c)] = 1; g[:, i, :len(c)] = clean[t] + vec[:, P.ctx(t)[1]]
                def hk(l):
                    def f(h, hook): h = h.clone(); h[:, :lc] += mask * inside(g[l] - h[:, :lc], l); return h
                    return f
                hooks = [(HOOK(l), hk(l)) for l in range(nl)]
            h = model.run_with_hooks(x, return_type="logits", fwd_hooks=hooks); out.append((torch.log_softmax(h[:, :-1].float(), -1).gather(-1, x[:, 1:, None])[..., 0] * tm).sum(1).cpu())
        return torch.cat(out).view(n, len(NAMES))
    base = score(C); assert torch.allclose(score(C, 0 * v[0]), base, atol=3e-2)
    if a.sub == "prime": R = torch.stack([score([src[s][(7 * i + 3) % len(src[s])] for i in range(n)]) - base for s in names])
    else: R = torch.stack([score(C, a.strength * v[k]) - base for k in range(len(names))])
    out = HERE / "results_inventory" / (("smoke_" if sm else "") + f"seed{a.seed}"); out.mkdir(parents=True, exist_ok=True); torch.save(dict(R=R, base=base, vectors=names, targets=NAMES, count=count, texts={s: src[s][:5] for s in names}, size=v.flatten(1).norm(dim=1).cpu(), args=vars(a)), out / f"{a.sub}_{a.source}.pt"); print(f"saved {a.sub} {a.source} {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
