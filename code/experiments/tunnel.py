# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Is there an abstract "copy the structure" channel? One layer; swap DAS on the PRIME, next sentence starts from nothing.

    python tunnel.py --layer 6 [--smoke]      python tunnel.py --heads [--smoke]

Train sets: AP (active/passive), DP (double object / prepositional), MIX (both, equal weight; rank 1, 2, 4).
MATCH loss: after the swap, the POS-tag distribution at EVERY word of the next sentence (from its first word on) must equal that of the run with the
other prime: sum KL(imitated||patched) / sum KL(imitated||clean), averaged over alternations, + W_LE * JS of words within tags. Nothing is forced.
Tests (unseen prime verbs, donor = another sentence of the opposite structure):
  AP  "The X" -> is | verbs;  "The X is" -> participle | the, a...       DP  "The farmer gives the dog" -> to | a, the, some...
  A direction trained on one alternation and swapped in the other needs no assumption about its sign.
Also: value of the direction in each structure incl. locatives ("The king sleeps by the rabbit."), vectors on a neutral context, free generation.
Swap by linear role: The | N1 | verb phrase | next word(s) | last phrase | period (DP: The | N1 | V | first object | second object | period).
--heads: swap single attention-head outputs at the last target token between the two prime versions; do the same heads carry both alternations?
"""
import argparse, csv, json, random, re, statistics as st, time
from collections import defaultdict
import torch
from steer import BE_ANY, HERE, HOOK, NEUTRAL, Data, load_hooked_transformer_model, lse, save
from seq_items import OTHER_PARTICIPLES, ROOT
from tagdas import kl
from tags import lexicon, matrix
from two_tracks import Two, critical
W_LE = 5.; ALT = {"AP": ("ACT", "PAS"), "DP": ("DO", "PO")}; MET = ("is", "participle", "to")


class Tunnel(Two):
    def __init__(self, model, D, layer, dev, M, seed):
        self.m, self.D, self.l, self.dev, self.src = model, D, layer, dev, {}
        self.M = M.to(dev); self.Mt = self.M.clone(); self.Mt[D.never_verbs] = 0; self.keep = self.Mt.sum(1) > 0; rng = random.Random(seed)
        dp = [dict(DO=r["DO"].strip().rstrip(".") + ".", PO=r["PO"].strip().rstrip(".") + ".", verb=r["DO"].split()[2]) for r in csv.DictReader(open(ROOT / "patching_priming_data/schoonbaert_english_do_po_stims.csv"))]
        v = sorted({x["verb"] for x in dp}); rng.shuffle(v); self.dp_verbs = dict(test=v[:2], val=v[2:3], train=v[3:])
        t = defaultdict(dict)
        for r in csv.DictReader(open(ROOT / "patching_priming_data/patching_do_po_english.csv")): t[r["id"]][r["do_po"]] = r["sentence"].strip().rstrip(".").split()
        t = [dict(DO=x["DO"], PO=x["PO"], verb=x["DO"][2]) for x in t.values() if len(x) == 2 and x["DO"][:5] == x["PO"][:5] and x["PO"][5:6] == ["to"] and x["DO"][5] != "to"]; rng.shuffle(t); n = len(t)
        self.P = {"AP": D.split, "DP": {k: [x for x in dp if x["verb"] in w] for k, w in self.dp_verbs.items()}}
        full = lambda y: dict(ACT=f"{y['subj']} {y['s']} the {y['ACT'].rstrip('.').split()[-1]}".split(), PAS=f"{y['subj']} is {y['pp']} by the {y['ACT'].rstrip('.').split()[-1]}".split())
        self.Y = {"AP": {k: [full(y) for y in z] for k, z in D.split.items()}, "DP": dict(test=t[:n // 3], val=t[n // 3:n // 2], train=t[n // 2:])}
        self.det = D.one("a an the some his her their this that my your another two".split()); self.to = D.one(["to"])
        self.diff = {a: torch.stack([(self.source(x, f1) - self.source(x, f0))[2:].mean(0) for x in self.P[a]["train"]]).mean(0) for a, (f0, f1) in ALT.items()}

    def roles(self, x, form):
        if form in ("ACT", "PAS"): return super().roles(x, form)
        w = x[form].rstrip(".").split(); parts = [[w[0]], [w[1]], [w[2]], w[3:5], w[5:]]; ids, r = [], []
        for k, p in enumerate(parts):
            for q in p: t = self.D.ids(q if not ids else " " + q); ids += t; r += [k] * len(t)
        return ids + self.D.ids("."), r + [5]

    def plain(self, s):
        """a context sentence without a structure pair: role 0 = The, 1 = the rest"""
        q = self.D.ids(s); return q, [0] + [1] * (len(q) - 1)

    def fwd(self, enc, u=None, v=None, every=True):
        """enc: [(prime ids, roles, donor [6, d] or None, target words)]; log-probs before every target word (or only at the end), job, position"""
        seqs, where = [], []
        for i, (a, _, _, ws) in enumerate(enc):
            q = list(a)
            for k, w in enumerate(ws):
                if every: where.append((i, len(q) - 1, k))
                q = q + self.D.ids(" " + w)
            if not every: where.append((i, len(q) - 1, 0))
            seqs.append(q)
        T = max(map(len, seqs)); x = torch.zeros(len(seqs), T, dtype=torch.long, device=self.dev); m = torch.zeros(len(seqs), T, 1, device=self.dev); hooks = []
        for i, q in enumerate(seqs): x[i, :len(q)] = torch.tensor(q, device=self.dev)
        if u is not None:
            S = torch.zeros(len(seqs), T, self.m.cfg.d_model, device=self.dev)
            for i, (_, r, z, _) in enumerate(enc): S[i, :len(r)] = z[r]; m[i, :len(r)] = 1
            hooks = [(HOOK(self.l), lambda h, hook: h + m * ((S - h) @ u @ u.T))]
        if v is not None:
            for i, (_, r, _, _) in enumerate(enc): m[i, 1:len(r)] = 1
            hooks = [(HOOK(self.l), lambda h, hook: h + m * v)]
        h = self.m.run_with_hooks(x, return_type="logits", fwd_hooks=hooks); i, t, k = map(list, zip(*where)); return torch.log_softmax(h[i, t].float(), -1), i, k


def batch(T, alt, pairs):
    """each (prime pair, donor pair, target) -> 2 target forms x 2 primes; twin = same target after the other prime"""
    enc, twin = [], []
    for x, z, y in pairs:
        for g in ALT[alt]:
            for n, (f, o) in enumerate((ALT[alt], ALT[alt][::-1])): enc.append((*T.roles(x, f), T.source(z, o), y[g])); twin.append(len(enc) if n == 0 else len(enc) - 2)
    return enc, twin


def loss_of(T, U, data):
    u = torch.linalg.qr(U)[0]; tot, out = 0., {}
    for alt, pairs in data.items():
        enc, twin = batch(T, alt, pairs)
        with torch.no_grad(): c, i, k = T.fwd(enc); at = {q: n for n, q in enumerate(zip(i, k))}; tc = T.tags(c, T.Mt); goal = tc[[at[twin[a], b] for a, b in zip(i, k)]]
        p, _, _ = T.fwd(enc, u=u); fit, le = kl(goal, T.tags(p, T.Mt)).sum() / kl(goal, tc).sum(), T.words_js(p, c); tot = tot + (fit + W_LE * le) / len(data); out |= {f"{alt} fit": float(fit.detach()), f"{alt} js": float(le.detach())}
    return tot, out


def train(T, alts, rank, seed, iters):
    torch.manual_seed(seed); rng = random.Random(seed); U = torch.randn(T.m.cfg.d_model, rank, device=T.dev).requires_grad_(); opt = torch.optim.Adam([U], lr=2e-2)
    def draw(k, n): return {a: [(x, x, rng.choice(T.Y[a][k])) for x in rng.choices(T.P[a][k], k=n)] for a in alts}
    val = draw("val", 20); best, stale = 1e9, 0
    for it in range(iters):
        if it % 20 == 0:
            with torch.no_grad(): v, o = loss_of(T, U, val)
            if float(v) < best - 1e-4: best, stale, keep, info = float(v), 0, torch.linalg.qr(U)[0].detach().clone(), dict(o, best_iter=it)
            else:
                stale += 1
                if stale >= 8: break
        opt.zero_grad(); loss_of(T, U, draw("train", 10))[0].backward(); opt.step()
    return keep, dict(info, last_iter=it)


def probes(T, alt, x, z, n, rng):
    """test contexts for one prime: (metric, target words, right ids, other ids)"""
    D = T.D
    if alt == "AP": (a, b) = critical(D, (x, z), True); return [r for s in D.new_subj[:n] for r in (("is", s.split(), *a), ("participle", s.split() + ["is"], *b))]
    return [("to", y["DO"][:5], T.to, T.det) for y in rng.sample([y for y in T.Y["DP"]["test"] if y["verb"] != x["verb"]], n)]


def share(q, g, b): return float(torch.sigmoid(lse(q, g) - lse(q, b)))


@torch.no_grad()
def swap_test(T, dirs, n):
    """% of priming moved, donor = other sentence. Returns per metric and direction: priming, % moved, 95% CI over primes (bootstrap)."""
    rows = []
    for alt, (f0, f1) in ALT.items():
        rng = random.Random(0); acc = defaultdict(lambda: defaultdict(list)); P = T.P[alt]["test"]; key = "pp" if alt == "AP" else "verb"
        for j, x in enumerate(P):
            z = rng.choice([z for z in P if z is not x and (alt == "DP" or z[key] != x[key])]); pr = probes(T, alt, x, z, n, rng)
            enc = [(*T.roles(x, f), T.source(z, o), w) for f, o in ((f0, f1), (f1, f0)) for _, w, _, _ in pr]; c = T.fwd(enc, every=False)[0]
            for nm, u in dirs.items():
                p = T.fwd(enc, u=u, every=False)[0]; k = len(pr); r = defaultdict(list)
                for i, (met, _, g, b) in enumerate(pr): s = [share(q, g, b) for q in (c[i], c[k + i], p[i], p[k + i])]; r[met].append((s[1] - s[0], (s[2] - s[0] + s[1] - s[3]) / 2))
                for met, v in r.items(): acc[met, nm][j] = [st.mean(q) for q in zip(*v)]
        for (met, nm), v in acc.items():
            v = list(v.values()); f = lambda w: 100 * sum(b for _, b in w) / sum(a for a, _ in w); bs = sorted(f(rng.choices(v, k=len(v))) for _ in range(500)); rows.append(dict(metric=met, direction=nm, priming=st.mean(a for a, _ in v), moved=f(v), lo=bs[12], hi=bs[487]))
    return rows


@torch.no_grad()
def readout(T, dirs, V, n):
    """value of each rank-1 direction per structure, and effect of real contexts / vectors on a neutral context (log-odds, change from neutral)"""
    N = [s.rstrip(".") for s in NEUTRAL]; obj = [x["ACT"].rstrip(".").split()[-1] for x in T.P["AP"]["test"]][:len(N)]; loc = {p: [f"{s} {p} the {o}." for s, o in zip(N, obj)] for p in ("by", "near")}
    ctx = {"neutral": [T.plain(s) for s in NEUTRAL], **{f: [T.roles(x, f) for x in T.P[a]["test"]] for a, fs in ALT.items() for f in fs}, "locative by": [T.plain(s) for s in loc["by"]], "locative near": [T.plain(s) for s in loc["near"]]}
    val = []
    for k, C in ctx.items():
        h = []
        for q, _ in C: z = {}; T.m.run_with_hooks(torch.tensor([q], device=T.dev), return_type=None, stop_at_layer=T.l + 1, fwd_hooks=[(HOOK(T.l), lambda a, hook: z.__setitem__(0, a[0].clone()))]); h.append(z[0][2:].mean(0))
        h = torch.stack(h); val += [dict(structure=k, direction=nm, value=float((h @ u[:, 0]).mean())) for nm, u in dirs.items() if u.shape[1] == 1]
    rng = random.Random(0); tg = [("is", s.split(), T.D.C["is"], T.D.C["s"] + T.D.C["s_new"]) for s in T.D.new_subj[:n]] + [("participle", s.split() + ["is"], T.D.C["pp"] + T.D.C["pp_new"], T.D.C["obj"]) for s in T.D.new_subj[:n]] + [("to", y["DO"][:5], T.to, T.det) for y in rng.sample(T.Y["DP"]["test"], n)]
    def odds(C, v=None):
        r = defaultdict(list); enc = [(*c, None, t[1]) for c in C for t in tg]
        for b in range(0, len(enc), 256):
            for q, i in zip(T.fwd(enc[b:b + 256], v=v, every=False)[0], range(b, b + 256)): m, _, g, o = tg[i % len(tg)]; r[m].append(float(lse(q, g) - lse(q, o)))
        return {m: st.mean(z) for m, z in r.items()}
    base = odds(ctx["neutral"]); eff = [dict(context=k, metric=m, change=x - base[m]) for k, C in ctx.items() if k != "neutral" for m, x in odds(C).items()] + [dict(context=k, metric=m, change=x - base[m]) for k, v in V.items() for m, x in odds(ctx["neutral"], v).items()]
    return val, eff


@torch.no_grad()
def generate(T, V, per, new, seed):
    """next sentence from nothing: no subject given"""
    pp = "|".join(sorted({x["pp"] for x in T.D.items} | set(OTHER_PARTICIPLES))); anyp = re.compile(rf"\b{BE_ANY} (?:\w+ly )?(?:{pp}|\w+ed)\b"); rows = []; test = T.P["AP"]["test"]
    for nm, (kind, v) in {"none": ("N", None), "real ACT": ("ACT", None), "real PAS": ("PAS", None), **{k: ("N", v) for k, v in V.items()}}.items():
        rng = random.Random(seed); torch.manual_seed(seed); C = [T.plain(rng.choice(NEUTRAL)) if kind == "N" else T.roles(rng.choice(test), kind) for _ in range(per)]; T_ = max(len(q) for q, _ in C); seqs = [list(q) for q, _ in C]
        for _ in range(new):
            L = max(map(len, seqs)); x = torch.zeros(per, L, dtype=torch.long, device=T.dev); m = torch.zeros(per, L, 1, device=T.dev)
            for i, q in enumerate(seqs): x[i, :len(q)] = torch.tensor(q, device=T.dev); m[i, 1:len(C[i][0])] = 1
            lg = T.m.run_with_hooks(x, return_type="logits", fwd_hooks=[] if v is None else [(HOOK(T.l), lambda h, hook: h + m * v)])[torch.arange(per), torch.tensor([len(q) - 1 for q in seqs])]
            for q, t in zip(seqs, torch.multinomial(torch.softmax(lg.float(), -1), 1)[:, 0].tolist()): q.append(t)
        for q, (c, _) in zip(seqs, C): t = T.D.tok.decode(q[len(c):]); rows.append(dict(vector=nm, any_passive=int(bool(anyp.search(t.lower()))), text=(T.D.tok.decode(c) + "|" + t).replace("\n", " / ")))
    return rows


@torch.no_grad()
def heads(T, n, smoke):
    """share of priming moved by giving ONE head's output at the last target token the value it has after the other prime"""
    from transformer_lens import utils
    res = {}; cfg = T.m.cfg
    for alt, (f0, f1) in ALT.items():
        rng = random.Random(1); P = rng.sample(T.P[alt]["train"], min(n, len(T.P[alt]["train"]))) + T.P[alt]["test"][:n]; pr = [(x, r) for x in P for r in probes(T, alt, x, x, 2, rng)]
        for met in [m for m in MET if (m == "to") == (alt == "DP")]:
            it = [(x, r) for x, r in pr if r[0] == met]; tk, last = {}, {}
            for f in (f0, f1): s = [T.roles(x, f)[0] + [t for w in r[1] for t in T.D.ids(" " + w)] for x, r in it]; L = max(map(len, s)); tk[f] = torch.tensor([q + [0] * (L - len(q)) for q in s], device=T.dev); last[f] = torch.tensor([len(q) - 1 for q in s], device=T.dev)
            R = torch.arange(len(it), device=T.dev); z = {f: {} for f in tk}; S = {}
            sh = lambda lg, f: torch.tensor([share(q, r[2], r[3]) for q, (_, r) in zip(torch.log_softmax(lg[R, last[f]].float(), -1), it)])
            for f in tk: S[f] = sh(T.m.run_with_hooks(tk[f], fwd_hooks=[(utils.get_act_name("z", l), lambda h, hook, l=l: z[f].__setitem__(l, h[R, last[f]].clone())) for l in range(cfg.n_layers)]), f)
            E = torch.zeros(cfg.n_layers, cfg.n_heads, len(it)); pri = (S[f1] - S[f0]).mean()
            for l in range(cfg.n_layers if not smoke else 1):
                for hd in range(cfg.n_heads):
                    for f, o, sg in ((f0, f1, 1), (f1, f0, -1)):
                        def patch(h, hook): h = h.clone(); h[R, last[f], hd] = z[o][l][:, hd]; return h
                        E[l, hd] += sg * (sh(T.m.run_with_hooks(tk[f], fwd_hooks=[(utils.get_act_name("z", l), patch)]), f) - S[f]) / 2
            res[met] = (E / pri, float(pri))
    return res


def tests(T):
    for k in ("train", "val", "test"): assert len(T.P["DP"][k]) >= 10 and len(T.Y["DP"][k]) >= 10, k
    x, z = T.P["DP"]["test"][:2]; assert all(T.roles(x, f)[0] == T.D.ids(x[f]) and sorted(set(T.roles(x, f)[1])) == list(range(6)) for f in ("DO", "PO")); y = T.Y["DP"]["test"][0]; assert not set(T.to) & set(T.det)
    with torch.no_grad():
        for alt in ALT:
            a, b = T.P[alt]["test"][:2]; enc, twin = batch(T, alt, [(a, b, T.Y[alt]["test"][0])]); c, i, k = T.fwd(enc); assert torch.allclose(c.exp(), T.fwd(enc, u=torch.zeros(768, 1, device=T.dev))[0].exp(), atol=1e-4)
            assert all(enc[t][3] == e[3] and enc[t][0] != e[0] for e, t in zip(enc, twin)) and torch.allclose(T.fwd(enc[1:2])[0].exp(), c[[n for n, q in enumerate(i) if q == 1]].exp(), atol=1e-3)
    print("tests ok; DP primes", {k: len(v) for k, v in T.P["DP"].items()}, "targets", {k: len(v) for k, v in T.Y["DP"].items()}, "verbs", T.dp_verbs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=6); ap.add_argument("--heads", action="store_true"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d = model.cfg.d_model
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}; D.never_verbs = D.one(sorted(D.held))
    T = Tunnel(model, D, a.layer, dev, matrix(tok, model.cfg.d_vocab_out, lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items])), a.seed); tests(T); sm = a.smoke
    out = HERE / "results_tunnel" / (("smoke_" if sm else "") + ("heads" if a.heads else f"layer{a.layer}") + f"_seed{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    if a.heads:
        H = heads(T, 4 if sm else 27, sm); M = {m: e.mean(2) for m, (e, _) in H.items()}; save(out / "heads.csv", [dict(metric=m, layer=l, head=h, moved=float(e[l, h])) for m, e in M.items() for l in range(12) for h in range(12)])
        cor = lambda x, y: float(torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1]); print("\n=== single heads, output at the last target token; % of priming moved")
        for m, e in M.items(): v, ix = e.flatten().sort(descending=True); E = H[m][0]; print(f"{m:11} priming {H[m][1]:.3f}  sum of heads {100 * float(e.sum()):.0f}%  split-half r {cor(E[:, :, ::2].mean(2), E[:, :, 1::2].mean(2)):.2f}  top: " + ", ".join(f"{int(i) // 12}.{int(i) % 12} {100 * float(x):.0f}%" for x, i in zip(v[:8], ix[:8])))
        for x, y in (("is", "participle"), ("is", "to"), ("participle", "to")): tp = lambda m: set(M[m].flatten().topk(10)[1].tolist()); print(f"correlation over 144 heads {x} ~ {y}: {cor(M[x], M[y]):+.2f}; shared among the top 10: {len(tp(x) & tp(y))} (chance 0.7)")
        print(f"{time.time() - t0:.0f}s"); return
    dirs, info = {}, {}
    for nm, alts, r in (("AP r1", ("AP",), 1), ("DP r1", ("DP",), 1), ("MIX r1", ("AP", "DP"), 1), ("MIX r2", ("AP", "DP"), 2), ("MIX r4", ("AP", "DP"), 4)): dirs[nm], info[nm] = train(T, alts, r, a.seed, 10 if sm else 500); print(nm, {k: round(v, 3) for k, v in info[nm].items()}, f"{time.time() - t0:.0f}s", flush=True)
    g = torch.Generator().manual_seed(a.seed); un = lambda z: (z / z.norm()).reshape(-1, 1).to(dev)
    for nm, alt in (("AP r1", "AP"), ("DP r1", "DP"), ("MIX r1", "AP")): dirs[nm] = dirs[nm] * torch.sign(dirs[nm][:, 0] @ T.diff[alt])      # + = toward PAS / PO
    dirs |= {"mean diff AP": un(T.diff["AP"]), "mean diff DP": un(T.diff["DP"]), "random r1": un(torch.randn(d, generator=g)), "random r4": torch.linalg.qr(torch.randn(d, 4, generator=g))[0].to(dev), "ceiling": torch.eye(d, device=dev)}
    torch.save({k: v.cpu() for k, v in dirs.items() if k != "ceiling"}, out / "directions.pt"); size = {k: float((T.diff[b] @ dirs[k])[0]) for k, b in (("AP r1", "AP"), ("DP r1", "DP"))}
    V = {f"{k} toward {f} 2x": 2 * s * size[k] * dirs[k][:, 0] for k, fs in (("AP r1", ("PAS", "ACT")), ("DP r1", ("PO", "DO"))) for f, s in zip(fs, (1, -1))}; V["random 2x"] = 2 * size["AP r1"] * dirs["random r1"][:, 0]
    sw = swap_test(T, dirs, 2 if sm else 6); val, eff = readout(T, dirs, V, 2 if sm else 8); gen = generate(T, V, 8 if sm else 250, 4 if sm else 20, a.seed)
    ov = lambda x, y: float(torch.linalg.matrix_norm(dirs[x].T @ dirs[y]) ** 2 / min(dirs[x].shape[1], dirs[y].shape[1]))
    for n, r in (("swap", sw), ("values", val), ("contexts", eff), ("generation", gen)): save(out / f"{n}.csv", r)
    json.dump(dict(vars(a), train=info, cos_AP_DP=float((dirs["AP r1"].T @ dirs["DP r1"])[0, 0]), dp_verbs=T.dp_verbs), open(out / "info.json", "w"), indent=1)
    print(f"\n=== layer {a.layer}: cos(AP, DP) {float((dirs['AP r1'].T @ dirs['DP r1'])[0, 0]):+.2f}; cos of mean differences {float((dirs['mean diff AP'].T @ dirs['mean diff DP'])[0, 0]):+.2f}; share of AP r1 / DP r1 inside MIX r2 {ov('AP r1', 'MIX r2'):.2f} / {ov('DP r1', 'MIX r2'):.2f}, MIX r4 {ov('AP r1', 'MIX r4'):.2f} / {ov('DP r1', 'MIX r4'):.2f}")
    X = {(r["direction"], r["metric"]): r for r in sw}; print("SWAP on real primes: % of priming moved [95% CI over primes]; priming " + ", ".join(f"{m} {X['AP r1', m]['priming']:.3f}" for m in MET))
    for k in dirs: print(f"  {k:13}" + "".join(f"{m:>12} {X[k, m]['moved']:4.0f} [{X[k, m]['lo']:.0f}, {X[k, m]['hi']:.0f}]" for m in MET))
    K = list(dict.fromkeys(r["context"] for r in eff)); Q = {(r["context"], r["metric"]): r["change"] for r in eff}; print("CONTEXT EFFECT on the next sentence, change in log-odds from neutral (is, participle: + = passive; to: + = PO)")
    for k in K: print(f"  {k:24}" + "".join(f"{m} {Q[k, m]:+.2f}   " for m in MET))
    W = {(r["structure"], r["direction"]): r["value"] for r in val}; print("VALUE of each direction by structure"); S = list(dict.fromkeys(r["structure"] for r in val))
    for k in ("AP r1", "DP r1", "MIX r1"): print(f"  {k:8}" + "  ".join(f"{s} {W[s, k]:+.1f}" for s in S))
    print("FREE GENERATION from nothing, % with any passive in 20 tokens: " + ", ".join(f"{k} {100 * st.mean(r['any_passive'] for r in gen if r['vector'] == k):.0f}" for k in dict.fromkeys(r["vector"] for r in gen))); print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__": main()
