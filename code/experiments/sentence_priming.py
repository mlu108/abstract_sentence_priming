# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Hypothesis 3: does a subspace explain structural priming as Michaelov, Arnett, Chang & Bergen (EMNLP 2023) define it? No training.

    python sentence_priming.py --layer 6 [--smoke]

P_N(T1 | prime) = P(T1 | prime) / (P(T1 | prime) + P(T0 | prime)), P = product over ALL tokens of the target sentence.  PRIMING = P_N(T1 | prime 1) - P_N(T1 | prime 0).
Stimuli: AP Hartsuiker (active / passive), DP Schoonbaert (DO / PO; primes with verbs unseen in training), GEN genitive ("The nun's hat is blue." / "The hat of the
nun is blue."), an alternation that NO direction was trained on; built here from the nouns of the DO/PO items. Prime and target share no content word.
SWAP   give the prime the other structure's values in the subspace (donor: another sentence, by linear role): % of priming moved (sufficient?)
REMOVE set the subspace to one constant on all prime tokens (but the first), in both primes: % of priming that disappears (necessary?)
Also given on the log-odds scale (less compressed when P_N is near 0 or 1). CIs: bootstrap over target items; p: sign-flip test over items, Benjamini-Hochberg.
Abstractness: AP primes in other surface forms (was, gets, no by) against the active prime.
"""
import argparse, csv, json, random, re, statistics as st, time
import torch
from steer import HERE, HOOK, Data, load_hooked_transformer_model, save
from seq_items import ROOT
DATA = ROOT / "patching_priming_data"; STOP = {"the", "a", "an", "is", "by", "to", "of", "was", "gets", "some"}
content = lambda *s: {w for t in s for w in re.findall(r"[a-z]+", t.lower())} - STOP - {"s"}
stem = lambda w: re.sub(r"(ed|es|s|ing|e)$", "", w)


def stimuli(D):
    """alternation -> (form 0, form 1, primes, targets); item = {form: list of role strings}"""
    h = {}
    for r in csv.DictReader(open(DATA / "hartsuiker_english_act_pas_stims.csv")): h.setdefault(r["id"], {})[r["act_pas"]] = r["sentence"].strip().rstrip(".")
    ap = []
    for x in h.values():
        a, p = x["ACT"].split(), x["PAS"].split()
        if len(a) == 5 and len(p) == 7: ap.append(dict(ACT=[a[0], a[1], a[2], a[3], a[4]], PAS=[p[0], p[1], " ".join(p[2:5]), p[5], p[6]], **{"was": [p[0], p[1], f"was {p[3]} by", p[5], p[6]], "gets": [p[0], p[1], f"gets {p[3]} by", p[5], p[6]], "no by": [p[0], p[1], f"is {p[3]}"]}, verb=p[3]))
    dp = []
    for r in csv.DictReader(open(DATA / "schoonbaert_english_do_po_stims.csv")):
        d, p = r["DO"].strip().rstrip(".").split(), r["PO"].strip().rstrip(".").split()
        if len(d) == 7 and len(p) == 8: dp.append(dict(DO=[d[0], d[1], d[2], " ".join(d[3:5]), " ".join(d[5:])], PO=[p[0], p[1], p[2], " ".join(p[3:5]), " ".join(p[5:])], verb=d[2], who=d[1], what=d[6]))
    col = "blue red green old new big small cheap".split(); gen, seen = [], set()
    for i, x in enumerate(dp):
        if (x["who"], x["what"]) not in seen: seen.add((x["who"], x["what"])); c = col[i % len(col)]; gen.append(dict(POS=["The", x["who"], "'s", x["what"], f"is {c}"], OF=["The", x["what"], "of the", x["who"], f"is {c}"], verb=c))
    return dict(AP=("ACT", "PAS", ap, ap), DP=("DO", "PO", dp, dp), GEN=("POS", "OF", gen, gen))


def text(parts): return " ".join(parts).replace(" 's", "'s") + "."


class Run:
    def __init__(self, m, D, layer, dev): self.m, self.D, self.l, self.dev, self.c = m, D, layer, dev, {}

    def enc(self, parts):
        ids, r = [], []
        for k, p in enumerate(parts): t = self.D.ids(p if k == 0 or p == "'s" else " " + p); ids += t; r += [k] * len(t)
        return ids + self.D.ids("."), r + [len(parts)]

    @torch.no_grad()
    def act(self, parts):
        """(roles, activations [tokens, d], role means)"""
        k = tuple(parts)
        if k not in self.c:
            ids, r = self.enc(parts); assert self.D.tok.decode(ids) == text(parts); z = {}; self.m.run_with_hooks(torch.tensor([ids], device=self.dev), return_type=None, stop_at_layer=self.l + 1, fwd_hooks=[(HOOK(self.l), lambda h, hook: z.__setitem__(0, h[0].clone()))]); q = torch.tensor(r, device=self.dev); self.c[k] = (ids, r, z[0], torch.stack([z[0][q == j].mean(0) for j in range(max(r) + 1)]))
        return self.c[k]

    @torch.no_grad()
    def logp(self, jobs, how=None):
        """jobs: [(prime parts, donor parts or None, target text)] -> log P(target | prime). how = ("swap", u) or ("set", u, value)"""
        out = []
        for b in range(0, len(jobs), 384):
            J = jobs[b:b + 384]; E = [(self.act(p), self.D.ids(" " + t)) for p, _, t in J]; L = max(len(e[0]) + len(t) for e, t in E); x = torch.zeros(len(J), L, dtype=torch.long, device=self.dev); m = torch.zeros(len(J), L, 1, device=self.dev); S = torch.zeros(len(J), L, self.m.cfg.d_model, device=self.dev); tm = torch.zeros(len(J), L - 1, device=self.dev)
            for i, ((_, q, _), (e, t)) in enumerate(zip(J, E)):
                n = len(e[0]); x[i, :n + len(t)] = torch.tensor(e[0] + t, device=self.dev); m[i, 1:n] = 1; tm[i, n - 1:n + len(t) - 1] = 1
                if how and how[0] == "swap": S[i, :n] = self.act(q)[3][e[1]]
            hk = [] if how is None else [(HOOK(self.l), (lambda h, hook: h + m * ((S - h) @ how[1] @ how[1].T)) if how[0] == "swap" else (lambda h, hook: h + m * ((how[2] - h @ how[1]) @ how[1].T)))]
            lp = torch.log_softmax(self.m.run_with_hooks(x, return_type="logits", fwd_hooks=hk).float()[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0]; out += (lp * tm).sum(1).tolist()
        return torch.tensor(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--layer", type=int, default=6); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--nat", default="", help="directory of natural.py results to test"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; sm = a.smoke
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); d = model.cfg.d_model
    for p in model.parameters(): p.requires_grad_(False)
    D = Data(tok, a.seed); R = Run(model, D, a.layer, dev); rng = random.Random(0); X = stimuli(D)
    O = {k: v.to(dev) for k, v in torch.load(HERE / f"results_tunnel/layer{a.layer}_seed{a.seed}/directions.pt").items()}; dpv = json.load(open(HERE / f"results_tunnel/layer{a.layer}_seed{a.seed}/info.json"))["dp_verbs"]; g = torch.Generator().manual_seed(5); rn = lambda r: torch.linalg.qr(torch.randn(d, r, generator=g))[0].to(dev)
    dirs = {k: O[k] for k in ("AP r1", "DP r1", "MIX r1", "MIX r2", "MIX r4")} | {"random r1": rn(1), "random r4": rn(4)}
    for v in ("natural", "enriched"):
        f = HERE / f"results_natural/layer{a.layer}_rank32_{v}_seed{a.seed}/subspaces.pt"
        if f.exists(): z = torch.load(f); dirs[f"natural-text r32 ({v})"] = z["NATURAL r32"].to(dev); dirs.setdefault("PCA r32", z["PCA r32"].to(dev)); dirs.setdefault("random r32", rn(32))
    if a.nat: z = torch.load(HERE / a.nat / "subspaces.pt"); dirs = {"AP r1": O["AP r1"], "DP r1": O["DP r1"], "MIX r4": O["MIX r4"], "natural-text r32": z["NATURAL r32"].to(dev), "PCA r32": z["PCA r32"].to(dev), "random r32": rn(32)}
    dirs["whole activation"] = torch.eye(d, device=dev)
    tr = {x["pp"] for x in D.split["train"]}; J = {}; npr = 1 if sm else 4
    for f, (f0, f1, P, Y) in X.items():
        P = [x for x in P if f != "DP" or x["verb"] not in dpv["train"]]; Y = Y[:8] if sm else Y; rows = []
        for i, y in enumerate(Y):
            cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [x for x in P if not cy & {stem(w) for w in content(*x[f0], *x[f1])}]
            for x in rng.sample(ok, min(npr, len(ok))): rows.append((i, x, rng.choice([z for z in P if z is not x]), y))
        J[f] = rows; print(f"{f}: {len(Y)} target items, {len(P)} primes, {len(rows)} pairs; e.g. {text(rows[0][1][f1])} -> {text(rows[0][3][f1])}" + (f"; prime verbs seen in training: {len({x['verb'] for x in P} & tr)} of {len({x['verb'] for x in P})}" if f == "AP" else ""))

    def measure(f, how, forms):
        """log-odds of target 1 per pair, for each prime form"""
        f0, f1 = X[f][:2]; jobs = [(x[p], z[f1 if p == f0 else f0], text(y[t])) for p in forms for t in (f0, f1) for _, x, z, y in J[f]]; q = R.logp(jobs, how).view(len(forms), 2, -1); return q[:, 1] - q[:, 0]
    zero = torch.zeros(d, 1, device=dev); q0 = measure("AP", None, ("ACT", "PAS")); assert torch.allclose(q0, measure("AP", ("swap", zero), ("ACT", "PAS")), atol=2e-2) and not torch.allclose(q0, measure("AP", ("swap", dirs["whole activation"]), ("ACT", "PAS")), atol=.1)
    j = J["AP"][0]; full = model(torch.tensor([R.enc(j[1]["PAS"])[0] + D.ids(" " + text(j[3]["PAS"]))], device=dev), return_type="logits")[0].float().log_softmax(-1); n = len(R.enc(j[1]["PAS"])[0]); t = D.ids(" " + text(j[3]["PAS"])); assert abs(sum(float(full[n - 1 + i, w]) for i, w in enumerate(t)) - float(R.logp([(j[1]["PAS"], None, text(j[3]["PAS"]))]))) < 1e-2; print("checks ok", flush=True)

    rb = random.Random(1); out_rows = []; pv = []
    def items(f, v): I = [r[0] for r in J[f]]; k = sorted(set(I)); return torch.stack([v[[n for n, i in enumerate(I) if i == q]].mean() for q in k])       # one value per target item
    def ci(fn, n): b = sorted(fn([rb.randrange(n) for _ in range(n)]) for _ in range(600)); return b[14], b[584]
    def flip(v): m = abs(float(v.mean())); s = torch.randint(0, 2, (4000, len(v)), generator=g) * 2. - 1; return (1 + int(((s * v).mean(1).abs() >= m - 1e-12).sum())) / 4001
    S = {"P_N": torch.sigmoid, "log-odds": lambda v: v}; print(f"\n=== layer {a.layer}")
    for f, (f0, f1, *_) in X.items():
        L = measure(f, None, (f0, f1)); C = torch.cat([R.act(x[p])[2][1:] for p in (f0, f1) for x in {id(r[1]): r[1] for r in J[f]}.values()]); base = {}
        for s, h in S.items(): v = items(f, h(L[1]) - h(L[0])); base[s] = v; lo, hi = ci(lambda i: float(v[i].mean()), len(v)); p = flip(v); pv.append((f, s, p)); print(f"[{f}] PRIMING ({s}): target {f1} after {f1} {float(h(L[1]).mean()):.3f}, after {f0} {float(h(L[0]).mean()):.3f}; effect {float(v.mean()):+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.4f}")
        for dn, u in dirs.items():
            sw = measure(f, ("swap", u), (f0, f1)); rm = measure(f, ("set", u, (C @ u).mean(0)), (f0, f1)) if dn != "whole activation" else None; line = ""
            for s, h in S.items():
                b = base[s]; mv = items(f, ((h(sw[0]) - h(L[0])) + (h(L[1]) - h(sw[1]))) / 2); res = {"moved": mv}
                if rm is not None: res["removed"] = b - items(f, h(rm[1]) - h(rm[0]))
                for k, v in res.items(): fn = lambda i: 100 * float(v[i].mean() / b[i].mean()); lo, hi = ci(fn, len(b)); e = fn(list(range(len(b)))); out_rows.append(dict(alternation=f, direction=dn, scale=s, test=k, percent=e, lo=lo, hi=hi, priming=float(b.mean()))); line += f"  {s} {k} {e:4.0f} [{lo:.0f}, {hi:.0f}]"
            print(f"   {dn:30}{line}", flush=True)
    forms = ("ACT", "PAS", "was", "gets", "no by"); L = measure("AP", None, forms); C = torch.cat([R.act(x[p])[2][1:] for p in ("ACT", "PAS") for x in {id(r[1]): r[1] for r in J["AP"]}.values()]); print("[AP] OTHER SURFACE FORMS of the prime: priming against the active prime (P_N), and % that disappears when the direction is removed")
    for dn in [k for k in ("AP r1", "MIX r4", "DP r1", "random r1", "natural-text r32", "PCA r32", "random r32") if k in dirs]:
        u = dirs[dn]; q = measure("AP", ("set", u, (C @ u).mean(0)), forms); line = ""
        for i, k in list(enumerate(forms))[1:]: b, r = (float((torch.sigmoid(z[i]) - torch.sigmoid(z[0])).mean()) for z in (L, q)); line += f"   {k}: {b:+.3f}, {100 * (1 - r / b):.0f}%"; out_rows.append(dict(alternation="AP", direction=dn, scale="P_N", test=f"removed, prime {k}", percent=100 * (1 - r / b), lo="", hi="", priming=b))
        print(f"   {dn:12}{line}")
    pv.sort(key=lambda x: x[2]); adj, m = {}, 1.
    for i in range(len(pv) - 1, -1, -1): m = min(m, pv[i][2] * len(pv) / (i + 1)); adj[pv[i][:2]] = m
    print("priming p-values, corrected: " + ", ".join(f"{k[0]} {k[1]} {v:.4f}" for k, v in adj.items()))
    out = HERE / "results_sentence" / (("smoke_" if sm else "") + (a.nat.rstrip("/").split("/")[-1] if a.nat else f"layer{a.layer}_seed{a.seed}")); out.mkdir(parents=True, exist_ok=True); save(out / "sentence_priming.csv", out_rows); print(f"saved {out}  {time.time() - t0:.0f}s")


if __name__ == "__main__": main()
