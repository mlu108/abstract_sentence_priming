# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""One "sentence structure" subspace from NATURAL text, tested zero-shot on ACT/PAS and DO/PO.

    python natural.py --layer 6 --rank 32 [--smoke]

Data: consecutive sentences of UD English EWT (documents split into train / val / test). --data clean: passives and datives (DO and PO) are
  REMOVED; natural: kept at their natural rate; enriched: context A is a passive in 1/4 and a dative in 1/4 of the training triples. Never our own stimuli.
Train: contexts A, B and Y = the sentence after A. Swap the subspace between A and B; at every word of Y the POS-tag distribution must equal the
  model's own distribution after the other context: sum KL(goal||patched) / sum KL(goal||clean) + W_LE * JS of words within tags. (The model is imitated, not the text.)
Swap "seg": as "role", with 5 consecutive parts of the sentence as roles, so that order is kept (the first token stays as it is).
Swap "mean": natural sentences have no common roles, so every context token (but the first) moves by P(mean of B - mean of A). "role": the swap used before.
Zero-shot tests: % of ACT/PAS and DO/PO priming moved (both swaps); specificity (target structure vs competitors); share of the trained directions
  inside the subspace. Controls of equal rank: random, PCA of the sentence means. Reference: AP r1 / DP r1 (trained on the constructions), all dimensions.
"""
import argparse, json, random, re, statistics as st, time
import torch
from steer import HERE, HOOK, Data, load_hooked_transformer_model, save
from seq_items import ROOT
from specificity import SAME, Spec, ap_structs, dp_structs, margin
from tagdas import kl
from tags import lexicon, matrix
from tunnel import ALT, MET, W_LE, Tunnel, swap_test
DAT = set("give show send hand sell offer throw lend bring tell teach pay write read grant assign recommend call feed pass mail award promise owe serve buy get make name bestow".split())


def corpus():
    """[(document, text, well-formed, kind)] in order; kind = pas, dat, both (loose filter: rather too many) or clean; strict datives are marked dat!"""
    out, doc, text, rows = [], None, None, []
    for line in open(ROOT / "external_data/ud_english_ewt/en_ewt-ud-train.conllu", encoding="utf-8"):
        if line.startswith("# newdoc"): doc = line.split("=")[-1].strip()
        elif line.startswith("# text ="): text = line.split("=", 1)[1].strip()
        elif line[0].isdigit(): f = line.rstrip("\n").split("\t"); rows += [f] if f[0].isdigit() else []
        elif not line.strip() and rows:
            rel = {f[7] for f in rows} | {p.split(":", 1)[-1] for f in rows for p in f[8].split("|")}; xp = [f[4] for f in rows]; lem = [f[2].lower() for f in rows]
            pas = any(":pass" in r or "agent" in r for r in rel) or any(lem[i] in ("be", "get") and "VBN" in xp[i + 1:i + 4] for i in range(len(rows)))
            dat = "iobj" in rel or any(l in DAT and x.startswith("V") and "to" in lem[i + 1:] for i, (l, x) in enumerate(zip(lem, xp)))
            strict = "iobj" in rel or any(f[2].lower() in DAT and f[4].startswith("V") and any(g[6] == f[0] and g[7].startswith("obl") and any(h[6] == g[0] and h[2].lower() == "to" for h in rows) for g in rows) for f in rows)
            w = text.split(); ok = 5 <= len(w) <= 20 and re.fullmatch(r"[A-Za-z0-9 ,.'!?;:\"$%()-]+", text) and text[0].isupper() and text[-1] in ".!?" and "www" not in text and "http" not in text
            out.append((doc, text, bool(ok), "both" if pas and dat else "pas" if pas else "dat!" if strict else "dat" if dat else "clean")); rows = []
    return out


def fold_of(C):
    """document -> 0 / 1, for training on one half and testing on the other"""
    d = sorted({c[0] for c in C}); random.Random(0).shuffle(d); return {q: i % 2 for i, q in enumerate(d)}


SEG = 5


class Nat(Tunnel):
    how = "role"

    @torch.no_grad()
    def mean_of(self, ids):
        k = tuple(ids)
        if k not in self.means: z = {}; self.m.run_with_hooks(torch.tensor([ids], device=self.dev), return_type=None, stop_at_layer=self.l + 1, fwd_hooks=[(HOOK(self.l), lambda h, hook: z.__setitem__(0, h[0, 1:].mean(0).clone()))]); self.means[k] = z[0]
        return self.means[k]

    def source(self, x, form): return super().source(x, form) if self.how == "role" else self.mean_of(self.roles(x, form)[0])[None].expand(6, -1)

    def fwd(self, enc, u=None, v=None, every=True):
        if self.how == "role" or u is None: return super().fwd(enc, u=u, v=v, every=every)
        seqs, where = [], []
        for i, (a, _, _, ws) in enumerate(enc):
            q = list(a)
            for k, w in enumerate(ws):
                if every: where.append((i, len(q) - 1, k))
                q = q + self.D.ids(" " + w)
            if not every: where.append((i, len(q) - 1, 0))
            seqs.append(q)
        T = max(map(len, seqs)); x = torch.zeros(len(seqs), T, dtype=torch.long, device=self.dev); m = torch.zeros(len(seqs), T, 1, device=self.dev); S = torch.stack([z[0] for _, _, z, _ in enc])
        for i, q in enumerate(seqs): x[i, :len(q)] = torch.tensor(q, device=self.dev); m[i, 1:len(enc[i][0])] = 1
        hook = lambda h, hook: h + m * ((S - (h * m).sum(1) / m.sum(1)) @ u @ u.T)[:, None]
        h = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=[(HOOK(self.l), hook)]); i, t, k = map(list, zip(*where)); return torch.log_softmax(h[i, t].float(), -1), i, k


def seg_enc(T, A, B, Y):
    """A's token roles (0 = first token, unchanged; 1..5 = part of the sentence) and the donor's mean per part"""
    def f(ids):
        k = ("seg", *ids)
        if k not in T.means: z = {}; T.m.run_with_hooks(torch.tensor([ids], device=T.dev), return_type=None, stop_at_layer=T.l + 1, fwd_hooks=[(HOOK(T.l), lambda h, hook: z.__setitem__(0, h[0].detach().clone()))]); n = len(ids) - 1; r = [0] + [1 + t * SEG // n for t in range(n)]; q = torch.tensor(r, device=T.dev); T.means[k] = (r, torch.stack([z[0][q == j].mean(0) for j in range(SEG + 1)]))
        return T.means[k]
    (r, own), (_, don) = f(A), f(B); return A, r, torch.cat([own[:1], don[1:]]), Y


def nat_run(T, trip, u):
    """trip: [(A ids, B ids, words of Y)] -> KL(goal||patched), KL(goal||clean) per position, JS, triple, word position"""
    old = T.how; T.how = "role" if T.nat == "seg" else "mean"
    enc = [e for A, B, Y in trip for e in (seg_enc(T, A, B, Y), seg_enc(T, B, A, Y))] if T.nat == "seg" else [e for A, B, Y in trip for e in ((A, [0] * len(A), T.mean_of(B)[None], Y), (B, [0] * len(B), T.mean_of(A)[None], Y))]
    with torch.no_grad(): c, i, k = T.fwd(enc); at = {q: n for n, q in enumerate(zip(i, k))}; tc = T.tags(c, T.Mt); goal = tc[[at[a ^ 1, b] for a, b in zip(i, k)]]
    p = T.fwd(enc, u=u)[0]; T.how = old; return kl(goal, T.tags(p, T.Mt)), kl(goal, tc), T.words_js(p, c), i, k


def nat_loss(T, U, trip):
    a, b, js, _, _ = nat_run(T, trip, torch.linalg.qr(U)[0]); f = a.sum() / b.sum(); return f + W_LE * js, float(f.detach()), float(js.detach())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=6); ap.add_argument("--rank", type=int, default=32); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--iters", type=int, default=2400); ap.add_argument("--data", default="clean", choices=["clean", "natural", "enriched"]); ap.add_argument("--swap", default="mean", choices=["mean", "seg"]); ap.add_argument("--fold", type=int, default=-1, help="0 / 1: this half of the documents is only for testing"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; sm = a.smoke
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d = model.cfg.d_model
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}; D.never_verbs = D.one(sorted(D.held))
    lex = lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items]); T = Nat(model, D, a.layer, dev, matrix(tok, model.cfg.d_vocab_out, lex), a.seed); T.means = {}; T.nat = a.swap
    C = corpus(); docs = sorted({c[0] for c in C}); random.Random(0).shuffle(docs); n = len(docs); part = {q: "test" if i < n // 10 else "val" if i < n // 5 else "train" for i, q in enumerate(docs)}
    if a.fold >= 0: fo = fold_of(C); part = {q: "test" if fo[q] == a.fold else "val" if part[q] == "val" else "train" for q in docs}
    N = {k: [] for k in ("train", "val", "test")}; F = {k: [] for k in N}
    for x, y in zip(C, C[1:]):
        if x[0] == y[0] and x[2] and y[2] and len(D.ids(x[1])) > SEG:
            q = (D.ids(x[1]), y[1].split()[:12], x[0], x[3]); F[part[x[0]]].append(q)
            if x[3] == y[3] == "clean": N[part[x[0]]].append(q)
    print(f"sentences {len(C)}, well-formed {sum(c[2] for c in C)}, of these without passive / dative {sum(c[2] and c[3] == 'clean' for c in C)}; clean pairs", {k: len(v) for k, v in N.items()}, "all pairs", {k: (len(v), {g: sum(q[3] == g for q in v) for g in ("pas", "both", "dat!")}) for k, v in F.items()}, flush=True)
    PASV = {k: [q for q in v if q[3] in ("pas", "both")] for k, v in F.items()}; DATV = {k: [q for q in v if q[3] == "dat!"] for k, v in F.items()}
    def draw(k, m, rng, data="clean"):
        out = []
        while len(out) < m:
            if data == "clean": P, Q = N[k], N[k]
            elif data == "natural": P, Q = F[k], F[k]
            elif data == "passive": P, Q = PASV[k], N[k]
            else: P, Q = (PASV[k], DATV[k], F[k], F[k])[rng.randrange(4)], F[k]
            x, z = rng.choice(P), rng.choice(Q)
            if x[2] != z[2]: out.append((x[0], z[0], x[1]))
        return out
    T.how = "mean"; t = draw("test", 4, random.Random(0)); same = [(A, A, Y) for A, _, Y in t]                      # donor = itself: nothing changes; real donor: something does
    I = torch.eye(d, device=dev); assert float(nat_run(T, same, I)[2]) < 1e-5 or a.swap == "seg"; assert float(nat_run(T, t, torch.zeros(d, 1, device=dev))[2]) < 1e-5 and float(nat_run(T, t, I)[2]) > 1e-4; print("checks ok", flush=True)

    rng = random.Random(a.seed); torch.manual_seed(a.seed); U = torch.randn(d, a.rank, device=dev).requires_grad_(); opt = torch.optim.Adam([U], lr=1e-2); val = [draw("val", 16, random.Random(s), a.data) for s in range(1 if sm else 6)]; best, stale, log = 1e9, 0, []
    for it in range(20 if sm else a.iters):
        if it % (10 if sm else 40) == 0:
            with torch.no_grad(): r = [nat_loss(T, U, v) for v in val]; v = st.fmean(float(x[0]) for x in r)
            log.append(dict(iter=it, val=v, fit=st.fmean(x[1] for x in r), js=st.fmean(x[2] for x in r))); print({k: round(x, 4) for k, x in log[-1].items()}, f"{time.time() - t0:.0f}s", flush=True)
            if v < best - 1e-3: best, stale, keep = v, 0, torch.linalg.qr(U)[0].detach().clone()
            else:
                stale += 1
                if stale >= 6: break
        opt.zero_grad(); nat_loss(T, U, draw("train", 16, rng, a.data))[0].backward(); opt.step()

    torch.save(dict(U=keep.cpu(), args=vars(a), log=log), HERE / "results_natural" / f"trained_{'smoke_' if sm else ''}layer{a.layer}_rank{a.rank}_{a.data}_{a.swap}_fold{a.fold}_seed{a.seed}.pt")
    run = f"layer{a.layer}_seed{a.seed}"; O = {k: v.to(dev) for k, v in torch.load(HERE / f"results_tunnel/{run}/directions.pt").items()}; Bw = torch.load(HERE / f"results_two_tracks/{run}/B.pt")["PAS"].to(dev)
    mu = torch.stack([T.mean_of(x[0]) for x in random.Random(1).sample(*(lambda P: (P, min(len(P), 100 if sm else 1600)))(N["train"] if a.data == "clean" else F["train"]))]); g = torch.Generator().manual_seed(1); r = a.rank
    dirs = {f"NATURAL r{r}": keep, f"PCA r{r}": torch.linalg.svd(mu - mu.mean(0), full_matrices=False)[2][:r].T, f"random r{r}": torch.linalg.qr(torch.randn(d, r, generator=g))[0].to(dev), "AP r1": O["AP r1"], "DP r1": O["DP r1"], "MIX r4": O["MIX r4"], "all": I}
    out = HERE / "results_natural" / (("smoke_" if sm else "") + f"layer{a.layer}_rank{r}_{a.data}_seed{a.seed}" + (f"_{a.swap}_fold{a.fold}" if a.fold >= 0 else "")); out.mkdir(parents=True, exist_ok=True); torch.save({k: v.cpu() for k, v in dirs.items() if k != "all"}, out / "subspaces.pt")

    te = draw("test", 16 if sm else 256, random.Random(5)); nat = []; rb = random.Random(3); te += draw("test", 16 if sm else 128, random.Random(6), "passive"); n0 = len(te) - (16 if sm else 128); assert n0 % 16 == 0                             # held-out documents
    with torch.no_grad():
        for nm, u in dirs.items():
            acc = {}
            for b in range(0, len(te), 16):
                x, y, _, i, k = nat_run(T, te[b:b + 16], u)
                for p, q, i_, k_ in zip(x.tolist(), y.tolist(), i, k):
                    for w in (("all", "word 1" if k_ == 0 else "words 2-4" if k_ < 4 else "words 5+") if b < n0 else ("passive A",)): z = acc.setdefault(w, {}).setdefault(b + i_ // 2, [0, 0]); z[0] += p; z[1] += q
            tot = sum(z[1] for z in acc["all"].values())
            for w, z in acc.items(): f = lambda s: 100 * (1 - sum(z[j][0] for j in s) / sum(z[j][1] for j in s)); s = list(z); bs = sorted(f(rb.choices(s, k=len(s))) for _ in range(400)); nat.append(dict(subspace=nm, words=w, explained=f(s), lo=bs[10], hi=bs[389], share_of_effect=100 * sum(q[1] for q in z.values()) / tot))
    sw = []
    for how in ("mean", "role"): T.how = how; sw += [dict(x, swap=how) for x in swap_test(T, dirs, 2 if sm else 6)]
    # specificity, as in specificity.py (role swap, complete next sentences)
    T.how = "role"; S = Spec(T); rng = random.Random(0); ti, dp, ty = D.split["test"], T.P["DP"]["test"], T.Y["DP"]["test"]; W = []
    for i in range(6 if sm else 108): y = ti[i % len(ti)]; o = [x for x in ti if x["pp"] != y["pp"]]; x = rng.choice(o); dx = rng.choice(dp); W.append((x, rng.choice([q for q in o if q["pp"] != x["pp"]]), dx, rng.choice([q for q in dp if q is not dx]), D.new_subj[i % len(D.new_subj)].split(), y, ty[i % len(ty)], i))
    spec = []
    for f, (lo, hi), tg in (("AP", ALT["AP"], "passive"), ("DP", ALT["DP"], "PO (to)")):
        def score(form, how):
            J, at = [], []
            for x, z, dx, dz, sj, y, q, i in W:
                p, e = (x, z) if f == "AP" else (dx, dz); c = (*T.roles(p, form), T.source(e, hi if form == lo else lo))
                for k, (ws, gs) in (ap_structs(y, i, lex) if f == "AP" else dp_structs(q)).items(): J.append((c, sj if f == "AP" else q["DO"][:5], ws, gs)); at.append((k, i))
            return dict(zip(at, (s[0] for s in S.score(J, how))))
        base = score(lo, ("none", None))
        for nm, R in {"real prime": score(hi, ("none", None)), **{k: score(lo, ("swap", u)) for k, u in dirs.items()}}.items():
            X = {k: [R[k, i] - base[k, i] for i in range(len(W))] for k in dict.fromkeys(q[0] for q in base)}; m, l, h, c = margin(X, tg, [w[5]["pp"] if f == "AP" else w[6]["verb"] for w in W], rb, 50 if sm else 1000); spec.append(dict(family=f, subspace=nm, margin=m, lo=l, hi=h, best_competitor=c, **{k: st.fmean(v) for k, v in X.items()}))
    un = lambda z: z / z.norm(); vec = {"AP r1": O["AP r1"][:, 0], "DP r1": O["DP r1"][:, 0], "mean diff AP": O["mean diff AP"][:, 0], "mean diff DP": O["mean diff DP"][:, 0], "B (writing PAS)": un(Bw)}; ov = [dict(subspace=k, vector=n_, share=100 * float((dirs[k].T @ v).norm() ** 2)) for k in list(dirs)[:3] for n_, v in vec.items()]
    for nm, q in (("natural", nat), ("swap", sw), ("overlap", ov), ("training", log)): save(out / f"{nm}.csv", q)
    for f in ("AP", "DP"): save(out / f"specificity_{f}.csv", [x for x in spec if x["family"] == f])
    json.dump(dict(vars(a), pairs={k: len(v) for k, v in N.items()}), open(out / "info.json", "w"), indent=1)

    print(f"\n=== layer {a.layer}, rank {r}, data {a.data}\nNATURAL TEXT, unseen documents: % of the context's effect on upcoming POS tags moved [95% CI]"); H = {(x["subspace"], x["words"]): x for x in nat}; WW = ("all", "word 1", "words 2-4", "words 5+", "passive A")
    print("  share of the total effect: " + ", ".join(f"{w} {H['all', w]['share_of_effect']:.0f}%" for w in WW[:4]) + "; passive A = context A is a natural passive, B is not")
    for k in dirs: print(f"  {k:14}" + "".join(f"{w:>11} {H[k, w]['explained']:4.0f} [{H[k, w]['lo']:.0f}, {H[k, w]['hi']:.0f}]" for w in WW))
    X = {(x["swap"], x["direction"], x["metric"]): x for x in sw}
    for how in ("mean", "role"):
        print(f"ZERO-SHOT, % of priming moved, {how} swap")
        for k in dirs: print(f"  {k:14}" + "".join(f"{m:>12} {X[how, k, m]['moved']:4.0f} [{X[how, k, m]['lo']:.0f}, {X[how, k, m]['hi']:.0f}]" for m in MET))
    print("SPECIFICITY (role swap): target's change, best competitor, margin [95% CI]")
    for x in spec: tg = "passive" if x["family"] == "AP" else "PO (to)"; print(f"  {x['family']} {x['subspace']:14}{x[tg]:+.2f}   {x['margin']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] vs {x['best_competitor']}")
    print(f"INSIDE THE SUBSPACE, % of the vector (chance {100 * r / d:.0f})")
    for k in list(dirs)[:3]: print(f"  {k:14}" + "  ".join(f"{x['vector']} {x['share']:.0f}" for x in ov if x["subspace"] == k))
    print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
