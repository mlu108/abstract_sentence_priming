"""What does GPT-2 WRITE after a prime whose subspace was swapped?   (classic primes, no training; Sections 4.4 / 4.5)

    python code/experiments/swap_generate.py [--pairs 60 --samples 4]      # -> results/sec44/gen/generated.jsonl

Sentence completion, as in the human priming experiments: GPT-2 reads a prime, then the start of a new sentence, and writes the rest freely (top-p 0.9).
  ACT/PAS   prime + " The fly"            the verb is free: an active, a passive or something else can follow
  DO/PO     prime + " The monk throws"    a dative verb is given: "the sailor a hat" (DO), "a hat to the sailor" (PO) or something else can follow
Conditions, for a prime of each form:
  prime           the prime as it is (a real prime of that structure)
  trained/other   the prime with the trained subspace of a donor of the OTHER structure, at every token
  trained/same    ... of a donor of the SAME structure (control)
  random/other, random/same    the same with random subspaces (draws 21 and 22, half of the samples each)
  none            no prime at all, only the start of the sentence
Prime, donor and the start of the new sentence share no content word. The structure of what was written is labelled afterwards (label_prep.py; a language
model reads every sentence without knowing its condition), and gen_report.py counts structures, grammatical sentences, different verbs and copied words.
"""
import argparse, json, random, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prime_positions import HOOK, ROOT, Model, content, forms, pick_device, stem, stimuli, text      # noqa: E402
from probe import load_probe                                                                          # noqa: E402
END = (".", "!", "?", "\n")


def pairs_of(G, f, X, n_pairs):
    """[(target item index, prime entry, donor entry, target item)]; prime and donor share no content word with the target item"""
    f0, f1, Q = X[f][:3]; n = lambda s: len(G.ids(s)); E = []; rng = random.Random(0); J = []
    for i, x in enumerate(Q):
        for more in (0, 1):
            S, l = forms(f, x, more); s = next((s for s in S if n(s) == n(l)), None)
            if s: E.append(dict(i=i, more=more, t=(s, l), n=n(l), c={stem(w) for w in content(*x[f0], *x[f1])}))
    order = list(range(len(Q))); rng.shuffle(order)
    while len(J) < n_pairs:
        before = len(J)
        for i in order:
            y = Q[i]; cy = {stem(w) for w in content(*y[f0], *y[f1])}; ok = [e for e in E if not e["c"] & cy]
            x = rng.choice(ok); z = [e for e in ok if e["i"] != x["i"] and e["n"] == x["n"] and e["more"] == x["more"] and not e["c"] & x["c"]]
            if z and len(J) < n_pairs: J.append((i, x, rng.choice(z), y))
        assert len(J) > before
    return J


def start_of(f, y, j):
    """the given start of the new sentence"""
    if f == "AP": return "The " + (y["PAS"][1] if j % 2 == 0 else y["ACT"][1])          # the patient or the agent of the test item, in turn
    return " ".join(y["DO"][:3])                                                         # "The monk throws"


def write(G, S, jobs, steps, batch, gen, done_cb=None):
    """jobs: [(meta dict, prime text or None, donor text or None, subspace name or None, start)] -> rows with the written sentence.
    The donor's values go to every token of the prime but the first; if the two differ in length, a token takes the donor's token at the nearest relative position (the last one takes the last)."""
    dev, tok, rows = G.dev, G.m.tokenizer, []
    for b in range(0, len(jobs), batch):
        B = jobs[b:b + batch]; pre = [(G.ids(p) if p else []) for _, p, *_ in B]; seqs = [q + G.ids((" " if p else "") + st) for q, (_, p, _, _, st) in zip(pre, B)]; n0 = [len(s) for s in seqs]; T = max(n0) + steps
        V = torch.zeros(len(B), 12, T, 768, device=dev); M = torch.zeros(len(B), T, 1, device=dev); done = [False] * len(B)
        for i, (_, p, d, sub, _) in enumerate(B):
            if d:
                A = G.acts(d); n, nd = len(pre[i]), A.shape[1]; src = list(range(n)) if n == nd else [0] + [1 + round((t - 1) * (nd - 2) / max(1, n - 2)) for t in range(1, n)]
                V[i, :, :n] = A[:, src]; M[i, 1:n, 0] = 1
        groups = {sub: [i for i, j in enumerate(B) if j[3] == sub] for sub in {j[3] for j in B}}
        for _ in range(steps):
            x = torch.zeros(len(B), T, dtype=torch.long, device=dev)
            for i, s in enumerate(seqs): x[i, :len(s)] = torch.tensor(s, device=dev)
            last = torch.zeros(len(B), G.m.cfg.d_vocab)
            for sub, ix in groups.items():                                            # one forward pass per subspace
                hooks = []
                if sub is not None:
                    def hook_for(l, u=S[sub], ix=ix):
                        def fn(h, hook): e = V[ix, l, :h.shape[1]] - h; return h + M[ix, :h.shape[1]] * (e @ u[l] @ u[l].T)
                        return fn
                    hooks = [(HOOK(l), hook_for(l)) for l in range(12)]
                h = G.m.run_with_hooks(x[ix], return_type=None, stop_at_layer=12, fwd_hooks=hooks); pos = torch.tensor([len(seqs[i]) - 1 for i in ix], device=dev)
                last[ix] = G.m.unembed(G.m.ln_final(h[torch.arange(len(ix), device=dev), pos][:, None]))[:, 0].float().cpu()
            p = torch.softmax(last, -1); v, order = p.sort(-1, descending=True); v[v.cumsum(-1) - v > .9] = 0; nx = order.gather(1, torch.multinomial(v, 1, generator=gen))[:, 0].tolist()
            for i, t in enumerate(nx):
                if not done[i]: seqs[i].append(t); done[i] = any(e in tok.decode([t]) for e in END)
            if all(done): break
        for i, (m, p, d, sub, st) in enumerate(B):
            w = tok.decode(seqs[i][n0[i]:]); cut = min([w.index(e) for e in END if e in w] or [len(w)]); sent = (st + w[:cut + 1]).replace("\n", "").strip()
            rows.append(dict(m, prime=p, donor=d, subspace=sub, start=st, sentence=sent, complete=done[i] and "\n" not in w[:cut + 1]))
        print(f"   {min(b + batch, len(jobs))} of {len(jobs)}", flush=True)
        if done_cb: done_cb(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default=""); ap.add_argument("--pairs", type=int, default=60); ap.add_argument("--samples", type=int, default=4); ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--families", default="AP,DP"); ap.add_argument("--batch", type=int, default=240); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results/sec44/gen/generated.jsonl"); a = ap.parse_args()
    dev = pick_device(a.device); torch.set_grad_enabled(False); G = Model(dev); X = stimuli(None); tok = G.m.tokenizer; gen = torch.Generator().manual_seed(a.seed)
    rnd = lambda g: torch.linalg.qr(torch.randn(12, 768, 64, generator=torch.Generator().manual_seed(g)))[0].to(dev); S = {"trained": load_probe("joint").to(dev), "random 21": rnd(21), "random 22": rnd(22)}
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); rows = []
    for f in a.families.split(","):
        J = pairs_of(G, f, X, a.pairs); jobs = []                                         # job: (meta, prime text or None, donor text or None, subspace name or None, start)
        for j, (i, x, z, y) in enumerate(J):
            st = start_of(f, y, j)
            for s in range(a.samples):
                jobs.append((dict(cond="none", k=-1), None, None, None, st))
                for k in (0, 1):
                    jobs.append((dict(cond="prime", k=k), x["t"][k], None, None, st))
                    for sub in ("trained", "random"):
                        for kind in ("other", "same"): jobs.append((dict(cond=f"{sub}/{kind}", k=k), x["t"][k], z["t"][1 - k if kind == "other" else k], "trained" if sub == "trained" else f"random {21 + s % 2}", st))
            for m in jobs[-a.samples * 11:]: m[0].update(family=f, pair=j, item=i)
        print(f"[{f}] {len(J)} prime pairs, {len(jobs)} sentences to write; e.g. {J[0][1]['t'][0]} | {J[0][1]['t'][1]}  ->  {start_of(f, J[0][3], 0)} ...", flush=True)
        def save(part):
            with open(out, "w") as fh: [fh.write(json.dumps(r) + "\n") for r in rows + part]
        rows += write(G, S, jobs, a.steps, a.batch, gen, save)
    print(f"saved {len(rows)} sentences to {out}")


if __name__ == "__main__": main()
