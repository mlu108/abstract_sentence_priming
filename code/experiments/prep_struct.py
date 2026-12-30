# Helper module: only some of its functions are used here; running it as a script is not supported in this repository.
"""Training triples with a teacher-forced sentence of the DONOR's structure, and averaged goals.  python prep_struct.py   (GPU, minutes)  -> <pool folder>/struct_triples.pt

A, B: same number of tokens, different structure (key of harvest_pos.py). YA, YB: other sentences with the structure of A / B, no word in common with A or B. The swap A <- B is read on YB, B <- A on YA.
Goals per word of Y, POS distributions:  like_own, like_donor = mean prediction after 24 OTHER contexts with the structure of the context / of the donor (two halves of 12 are kept to test reliability).
Splits: 15% of the structures are never trained on ("unseen"); 10% of the documents of the others are for validation / test ("seen").
"""
import tags2                                                                # first: may add POS classes (H3_TAGS=2)
import json, random, time
from pathlib import Path
import torch
from steer import Data, load_hooked_transformer_model
from natural import Nat
from tagdas import kl
from tags import lexicon, matrix
POOL = Path(__import__("os").environ.get("POOL") or Path(__file__).resolve().parents[2] / "data"); NC = 24; W = 12


def tools(dev, seed=42):
    model, tok = load_hooked_transformer_model("gpt2-small"); model.to(dev).eval(); [p.requires_grad_(False) for p in model.parameters()]
    D = Data(tok, seed); D.items = [x for x in D.items if len(x["ACT"].split()) == 5 and len(x["PAS"].split()) == 7]; D.split = {k: [x for x in v if x in D.items] for k, v in D.split.items()}; D.never_verbs = D.one(sorted(D.held))
    return model, D, Nat(model, D, 6, dev, matrix(tok, model.cfg.d_vocab_out, lexicon([x["pp"] for x in D.items], [x["s"] for x in D.items])), seed)


def shift(own, a, b):
    """own prediction, changed only by what the donor's structure adds on average"""
    q = own * (b.clamp_min(1e-5) / a.clamp_min(1e-5)); return q / q.sum(-1, keepdim=True)


def main():
    t0 = time.time(); dev = "cuda"; model, D, T = tools(dev); rng = random.Random(0); R = [json.loads(l) for l in open(POOL / "pos_pool.jsonl")]
    for r in R: r["q"] = D.ids(r["text"]); r["w"] = r["text"].split()[:W]; r["Y"] = [D.ids(" " + w) for w in r["w"]]; r["c"] = {w.strip(".,!?;:\"'()").lower() for w in r["w"] if len(w) > 3}
    keys = sorted({r["key"] for r in R}); rng.shuffle(keys); un = set(keys[:len(keys) * 15 // 100]); docs = sorted({r["doc"] for r in R}); rng.shuffle(docs); hd = set(docs[:len(docs) // 10]); print(len(R), "sentences,", len(keys), "structures,", len(un), "unseen", f"{time.time() - t0:.0f}s", flush=True)
    part = {"train": [r for r in R if r["key"] not in un and r["doc"] not in hd], "seen": [r for r in R if r["key"] not in un and r["doc"] in hd], "unseen": [r for r in R if r["key"] in un]}; out = {}
    for name, n in (("train", 4000), ("val", 192), ("seen", 512), ("unseen", 512)):
        G, L = {}, {}
        for r in part["seen" if name == "val" else name]: G.setdefault(r["key"], []).append(r)
        big = {}; [big.setdefault(r["key"], []).append(r) for r in (part["unseen"] if name == "unseen" else part["train"])]; G = {k: v for k, v in G.items() if len(v) >= 3 and len(big[k]) >= NC + 8}; [L.setdefault(len(r["q"]), {}).setdefault(k, []).append(r) for k, v in G.items() for r in v]; ks = list(G); wt = [len(big[k]) ** .5 for k in ks]; X = []
        while len(X) < n:
            z = rng.choice(G[rng.choices(ks, wt)[0]]); M = [k for k in L[len(z["q"])] if k != z["key"]]
            if len(z["q"]) < 7 or not M: continue
            x = rng.choice(L[len(z["q"])][rng.choices(M, [len(big[k]) ** .5 for k in M])[0]]); ys = []
            for r in (x, z): ys.append(next((y for y in rng.sample(G[r["key"]], min(20, len(G[r["key"]]))) if y["doc"] not in (x["doc"], z["doc"]) and not y["c"] & (x["c"] | z["c"])), None))
            if None in ys: continue
            for own, don, y in ((x, z, ys[1]), (z, x, ys[0])): X.append(dict(own=own, don=don, y=y, C=[rng.sample([r for r in rng.sample(big[k["key"]], min(NC + 8, len(big[k["key"]]))) if r["text"] not in (k["text"], y["text"], x["text"], z["text"])], NC) for k in (own, don)]))
        J = [(r["q"], i, c, h) for i, e in enumerate(X) for c, r, h in [(0, e["own"], 0), (1, e["don"], 0)] + [(2 + s, r, m % 2) for s in (0, 1) for m, r in enumerate(e["C"][s])]]; J.sort(key=lambda j: len(j[0]) + sum(map(len, X[j[1]]["y"]["Y"]))); acc = torch.zeros(len(X), 4, 2, W, T.Mt.shape[1], device=dev)
        with torch.no_grad():
            for b in range(0, len(J), 512):
                S, e, s, i, c, h, w = [], [], [], [], [], [], []
                for m, (q, ii, cc, hh) in enumerate(J[b:b + 512]):
                    q = list(q)
                    for k, y in enumerate(X[ii]["y"]["Y"]): e.append(m); s.append(len(q) - 1); i.append(ii); c.append(cc); h.append(hh); w.append(k); q = q + y
                    S.append(q)
                m = max(map(len, S)); x = torch.tensor([q + [0] * (m - len(q)) for q in S], device=dev); hid = model(x, return_type=None, stop_at_layer=model.cfg.n_layers); p = T.tags(torch.log_softmax(model.unembed(model.ln_final(hid)[e, s]).float(), -1), T.Mt)
                acc.index_put_((torch.tensor(i, device=dev), torch.tensor(c, device=dev), torch.tensor(h, device=dev), torch.tensor(w, device=dev)), p, accumulate=True)
        own, don, a, b_ = acc[:, 0, 0], acc[:, 1, 0], acc[:, 2] / (NC // 2), acc[:, 3] / (NC // 2); ok = torch.zeros(len(X), W, dtype=torch.bool, device=dev)
        for i, e in enumerate(X): ok[i, :len(e["y"]["Y"])] = True
        am, bm = a.mean(1), b_.mean(1); K = lambda u, v: float(kl(u[ok], v[ok]).mean()); lr = lambda h: (b_[:, h].clamp_min(1e-5).log() - a[:, h].clamp_min(1e-5).log())[ok]; wg = own[ok]; l0, l1 = lr(0), lr(1); l0, l1 = l0 - (wg * l0).sum(1, True), l1 - (wg * l1).sum(1, True); r = float((wg * l0 * l1).sum() / ((wg * l0 ** 2).sum() * (wg * l1 ** 2).sum()).sqrt())
        print(f"[{name}] {len(X)} swaps, {len({e['own']['key'] for e in X})} structures. KL per word: single donor against own context {K(don, own):.3f}; average donor-like against average own-like {K(bm, am):.4f}; two halves of the donor-like contexts {K(b_[:, 0], b_[:, 1]):.4f}; donor against its own average {K(bm, don):.3f}.  Structure effect, first half against second half: r = {r:.2f}  (24 contexts: {2 * r / (1 + r):.2f})   {time.time() - t0:.0f}s", flush=True)
        out[name] = dict(swaps=[dict(own=e["own"]["q"], don=e["don"]["q"], Y=e["y"]["Y"], text=(e["own"]["text"], e["don"]["text"], e["y"]["text"]), key=(e["own"]["key"], e["don"]["key"])) for e in X], like_own=am.cpu(), like_don=bm.cpu(), own=own.cpu(), don=don.cpu(), ok=ok.cpu())
    torch.save(out, POOL / "struct_triples.pt"); [print("  context:", e["text"][0], "| donor:", e["text"][1], "| read on:", e["text"][2], "|", e["key"]) for e in out["train"]["swaps"][:8]]


if __name__ == "__main__": main()
