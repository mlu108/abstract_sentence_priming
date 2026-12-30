# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""POS sequential DAS with the five-part swap at ONE layer, trained on natural text or on the published priming stimuli ("narrow").

    python sweep.py --layer 6 --train natural            python sweep.py --layer 6 --train narrow          [--smoke]

natural: consecutive sentences of UD English EWT, documents of fold 1 (fold 0 is for testing); passives and datives at their natural rate.
narrow:  the stimuli that Michaelov, Arnett et al. use (Hartsuiker ACT/PAS, Schoonbaert DO/PO, English) and our genitive items. Contexts A, B and next sentence Y are drawn
         at random from the pool (no content word shared between Y and A / B). Four training sets: AP+DP, AP+GEN, DP+GEN (one construction held out) and AP+DP+GEN.
Same loss as natural.py: after swapping the subspace, POS tags at every word of Y as after the other context. Rank 32.
Tests, on items that no training set contains: sentence-level priming (P_N) on AP, DP, GEN and on our own ACT/PAS sentences (APown); real passives vs matches (fold 0).
  parts = % moved by the five-part swap; gentle = % that disappears when each part is set to its mean over both structures; flat = one constant for all tokens.
"""
import argparse, csv, json, random, time
import torch
import natural as N_
from steer import HERE, HOOK, Data, load_hooked_transformer_model, lse, save
from natural import SEG, Nat, corpus, fold_of, nat_loss
from sentence_priming import content, stem, stimuli, text
from tags import lexicon, matrix
RANK = 32


def split(X):
    """alternation -> {train, val, test}: AP and DP by verb, GEN by possessor"""
    out = {}
    for f, (f0, f1, P, _) in X.items():
        key = (lambda x: x["verb"]) if f != "GEN" else (lambda x: x["POS"][1]); k = sorted({key(x) for x in P}); random.Random(3).shuffle(k); n = max(1, round(len(k) / 3)); m = max(1, round(len(k) / 8)); te, va = set(k[:n]), set(k[n:n + m])
        out[f] = {"test": [x for x in P if key(x) in te], "val": [x for x in P if key(x) in va], "train": [x for x in P if key(x) not in te | va]}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=6); ap.add_argument("--train", default="natural", choices=["natural", "narrow"]); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--iters", type=int, default=2400); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; sm = a.smoke
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d = model.cfg.d_model
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); ids = D.ids; D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}; D.never_verbs = D.one(sorted(D.held))
    T = Nat(model, D, a.layer, dev, matrix(tok, model.cfg.d_vocab_out, lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items])), a.seed); T.means = {}; T.nat = "seg"
    X = stimuli(D); K = split(X); own = [dict(ACT=[*x["ACT"].rstrip(".").split()], PAS=(lambda w: [w[0], w[1], " ".join(w[2:5]), w[5], w[6]])(x["PAS"].rstrip(".").split()), verb=x["pp"]) for x in D.split["test"]]
    tests = {f: (X[f][0], X[f][1], K[f]["test"]) for f in X} | {"APown": ("ACT", "PAS", own)}; print("items", {f: {k: len(v) for k, v in s.items()} for f, s in K.items()}, "APown", len(own), flush=True)

    # --- training
    C = corpus(); fo = fold_of(C); docs = sorted({c[0] for c in C}); random.Random(0).shuffle(docs); val_docs = set(docs[len(docs) // 10:len(docs) // 5]); F = {"train": [], "val": []}
    for x, y in zip(C, C[1:]):
        if x[0] == y[0] and x[2] and y[2] and len(ids(x[1])) > SEG and fo[x[0]] == 1: F["val" if x[0] in val_docs else "train"].append((ids(x[1]), y[1].split()[:12], x[0]))
    pool = {k: {f: [(ids(text(x[g])), text(x[g]).split(), {stem(w) for w in content(*x[X[f][0]], *x[X[f][1]])}) for x in K[f][k] for g in X[f][:2]] for f in X} for k in ("train", "val")}
    def draw(sets, k, m, rng):
        out = []
        while len(out) < m:
            if sets == ("natural",): x, z = rng.choice(F[k]), rng.choice(F[k]); ok = x[2] != z[2]; y = x[1]
            else: x, z, q = (rng.choice(pool[k][rng.choice(sets)]) for _ in range(3)); ok = x[0] != z[0] and not q[2] & (x[2] | z[2]); y = q[1]
            if ok: out.append((x[0], z[0], y))
        return out
    def fit(sets):
        rng = random.Random(a.seed); torch.manual_seed(a.seed); U = torch.randn(d, RANK, device=dev).requires_grad_(); opt = torch.optim.Adam([U], lr=1e-2); V = [draw(sets, "val", 16, random.Random(s)) for s in range(1 if sm else 6)]; best, stale = 1e9, 0; step = 10 if sm else 40
        for it in range(20 if sm else a.iters):
            if it % step == 0:
                with torch.no_grad(): r = [nat_loss(T, U, v) for v in V]; v = sum(float(q[0]) for q in r) / len(r); ft = sum(q[1] for q in r) / len(r)
                if v < best - 1e-3: best, stale, keep, info = v, 0, torch.linalg.qr(U)[0].detach().clone(), dict(best_iter=it, val=v, fit=ft)
                else:
                    stale += 1
                    if stale >= 6: break
            opt.zero_grad(); nat_loss(T, U, draw(sets, "train", 16, rng))[0].backward(); opt.step()
        return keep, dict(info, last=it)
    g = torch.Generator().manual_seed(21); dirs, info = {}, {}
    out = HERE / "results_sweep" / (("smoke_" if sm else "") + f"layer{a.layer}_{a.train}_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    for s in ([("natural",)] if a.train == "natural" else [("AP", "DP"), ("AP", "GEN"), ("DP", "GEN"), ("AP", "DP", "GEN")]):
        k = "+".join(s); dirs[k], info[k] = fit(s); print(f"trained on {k}: " + str({q: round(w, 3) for q, w in info[k].items()}) + f" {time.time() - t0:.0f}s", flush=True); torch.save(dict(U={q: w.cpu() for q, w in dirs.items()}, info=info), out / "trained.pt")
    src = [x[0] for x in F["train"]] if a.train == "natural" else [q[0] for f in X for q in pool["train"][f]]; mu = torch.stack([T.mean_of(q) for q in src]); dirs[f"PCA ({a.train})"] = torch.linalg.svd(mu - mu.mean(0), full_matrices=False)[2][:RANK].T; dirs["random"] = torch.linalg.qr(torch.randn(d, RANK, generator=g))[0].to(dev); dirs["whole activation"] = torch.eye(d, device=dev)

    # --- tests
    memo = {}; rb = random.Random(1); rows = []
    @torch.no_grad()
    def ctx(s):
        if s not in memo:
            q = ids(s); n = len(q) - 1; rt = torch.tensor([0] + [1 + t * SEG // n for t in range(n)], device=dev); z = {}; model.run_with_hooks(torch.tensor([q], device=dev), return_type=None, stop_at_layer=a.layer + 1, fwd_hooks=[(HOOK(a.layer), lambda h, hook: z.__setitem__(0, h[0].clone()))]); assert len(rt.unique()) == SEG + 1, s; memo[s] = (q, rt, z[0], torch.stack([z[0][rt == j].mean(0) for j in range(SEG + 1)]))
        return memo[s]
    @torch.no_grad()
    def run(jobs, u=None, last=False):
        """jobs: [(ctx, new activations or None, target ids)] -> log P(target), or the log-probs after it"""
        A = []
        for b in range(0, len(jobs), 192):
            J = jobs[b:b + 192]; L = max(len(c[0]) + len(t) for c, _, t in J); x = torch.zeros(len(J), L, dtype=torch.long, device=dev); m = torch.zeros(len(J), L, 1, device=dev); S = torch.zeros(len(J), L, d, device=dev); tm = torch.zeros(len(J), L - 1, device=dev); e = []
            for i, (c, s, t) in enumerate(J):
                n = len(c[0]); x[i, :n + len(t)] = torch.tensor(c[0] + t, device=dev); tm[i, n - 1:n + len(t) - 1] = 1; e.append(n + len(t) - 1)
                if s is not None: m[i, 1:n] = 1; S[i, :n] = s
            hk = [] if u is None else [(HOOK(a.layer), lambda h, hook: h + m * ((S - h) @ u @ u.T))]; h = model.run_with_hooks(x, return_type="logits", fwd_hooks=hk).float()
            A.append(torch.log_softmax(h[range(len(J)), e], -1).cpu() if last else (torch.log_softmax(h[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0] * tm).sum(1).cpu())
        return torch.cat(A)
    def report(data, k, kind, v, b):
        n = len(b); f = lambda s: 100 * float(v[s].mean() / b[s].mean()); q = sorted(f([rb.randrange(n) for _ in range(n)]) for _ in range(500)); r = dict(layer=a.layer, train=a.train, data=data, subspace=k, test=kind, percent=f(list(range(n))), lo=q[12], hi=q[487], base=float(b.mean()), n=n); rows.append(r); return f"{r['percent']:4.0f} [{r['lo']:.0f}, {r['hi']:.0f}]"
    def table(data, meas, base, unit):
        """meas(kind, u) -> [form 0, form 1] per unit"""
        c = meas(None, None); b = base(c[1] - c[0]); print(f"[{data}] effect {float(b.mean()):+.3f}, {len(b)} {unit}")
        assert torch.allclose(meas("parts", torch.zeros(d, 1, device=dev)), c, atol=3e-3)
        for k, u in dirs.items():
            L = []
            for kind in ("parts",) + (() if k == "whole activation" else ("gentle", "flat")): q = meas(kind, u); L.append(f"{kind} {report(data, k, kind, base(((q[0] - c[0]) + (c[1] - q[1])) / 2) if kind == 'parts' else b - base(q[1] - q[0]), b):>16}")
            print(f"   {k:18} " + "   ".join(L), flush=True)
    print(f"\n=== layer {a.layer}, trained on {a.train}")
    for f, (f0, f1, P) in tests.items():
        rng = random.Random(0); J = []
        for i, y in enumerate(P[:6] if sm else P):
            cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [x for x in P if not cy & {stem(w) for w in content(*x[f0], *x[f1])}]
            for x in rng.sample(ok, min(4, len(ok))): J.append((i, x, rng.choice([z for z in P if z is not x]), y))
        used = list({id(j[1]): j[1] for j in J}.values()); c_ = lambda x, k: ctx(text(x[k])); flat = torch.cat([c_(x, k)[2][1:] for x in used for k in (f0, f1)]).mean(0); pm = torch.stack([torch.stack([c_(x, k)[3] for x in used]).mean(0) for k in (f0, f1)]).mean(0); item = torch.tensor([j[0] for j in J])
        def meas(kind, u):
            jobs = []
            for k, o in ((f0, f1), (f1, f0)):
                for t in (f0, f1):
                    for _, x, z, y in J: c = c_(x, k); jobs.append((c, None if kind is None else c_(z, o)[3][c[1]] if kind == "parts" else flat[None].expand(len(c[0]), -1) if kind == "flat" else pm[c[1]], ids(" " + text(y[t]))))
            A = run(jobs, u).view(2, 2, -1); return torch.sigmoid(A[:, 1] - A[:, 0])
        table(f, meas, lambda v: torch.stack([v[item == i].mean() for i in item.unique()]), "items")
    R = list(csv.DictReader(open(HERE / "results_realpas/layer6_rank32_natural_seed42_seg_fold0/sets.csv")))[:10 if sm else None]; pp, ob = D.C["pp"] + D.C["pp_new"], D.C["obj"]; subj = D.new_subj[:3]; W = {(i, k): ctx(r[k]) for i, r in enumerate(R) for k in ("PAS", "be")}; ban = [{t for k in ("PAS", "be", "any") for t in ids(" " + r[k])} - set(ob) for r in R]; flat = torch.cat([W[i, "be"][2][1:] for i in range(len(R))]).mean(0); pm = torch.stack([c[3] for c in W.values()]).mean(0)      # texts only: the same for every layer
    def meas(kind, u):
        jobs = [(W[i, k], None if kind is None else W[i, o][3][W[i, k][1]] if kind == "parts" else flat[None].expand(len(W[i, k][0]), -1) if kind == "flat" else pm[W[i, k][1]], ids(f" {j} {w}")) for k, o in (("be", "PAS"), ("PAS", "be")) for i in range(len(R)) for j in subj for w in ("is", "was")]
        q = run(jobs, u, last=True); m = len(subj) * 2; return torch.tensor([float(torch.sigmoid(lse(q[n], [t for t in pp if t not in ban[(n // m) % len(R)]]) - lse(q[n], ob))) for n in range(len(jobs))]).view(2, len(R), m).mean(2)
    table("real passives", meas, lambda v: v, "matched sets")
    save(out / "results.csv", rows); json.dump(dict(vars(a), train_info=info, items={f: {k: len(v) for k, v in s.items()} for f, s in K.items()}), open(out / "info.json", "w"), indent=1); print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
