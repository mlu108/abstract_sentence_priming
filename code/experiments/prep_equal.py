"""Builds the training pairs (Section 2.1): data/pos_pool.jsonl -> data/struct_equal.pt

Structures (keys of harvest_pos.py) with a verb and 150+ sentences. 15% of them are never trained on ("unseen"); of the rest, 10% of the documents are held out ("seen" test, "val").
A pair = A, B with different structures and the same number of tokens, YA / YB = other sentences with the structure of A / B, no word (4+ letters, not one of the 150 most frequent) in common with A or B, other documents.
Both directions are used:  A <- B read on YB, goal = POS prediction on YB after the real B;   B <- A read on YA, goal = POS prediction on YA after the real A.
The mean after 24 other sentences of the donor's structure is stored for the test parts only.
"""
import json, random, time
from collections import Counter
import torch
from prep_struct import NC, POOL, W, tools
SMALL = 150; VERB = {"V", "BE", "HAVE", "MODAL", "VB"}; PARTS = (("train", 8000), ("val", 384), ("seen", 1024), ("unseen", 1024))


def split(D):
    rng = random.Random(0); R = [json.loads(l) for l in open(POOL / "pos_pool.jsonl")]; c = Counter(r["key"] for r in R); R = [r for r in R if c[r["key"]] >= SMALL and VERB & set(r["key"].split())]
    norm = lambda w: w.strip(".,!?;:\"'()").lower(); common = {w for w, _ in Counter(norm(w) for r in R for w in r["text"].split()).most_common(150)}                      # function words may be shared: some structures always contain "that", "with", ...
    for r in R: r["q"] = D.ids(r["text"]); r["Y"] = [D.ids(" " + w) for w in r["text"].split()[:W]]; r["c"] = {norm(w) for w in r["text"].split() if len(w) > 3} - common
    keys = sorted({r["key"] for r in R}); rng.shuffle(keys); un = set(keys[:len(keys) * 15 // 100]); docs = sorted({r["doc"] for r in R}); rng.shuffle(docs); hd = set(docs[:len(docs) // 10])
    return {"train": [r for r in R if r["key"] not in un and r["doc"] not in hd], "seen": [r for r in R if r["key"] not in un and r["doc"] in hd], "unseen": [r for r in R if r["key"] in un]}, un


def pairs(X, n, rng):
    """n swaps (n / 2 pairs), all structures equally often"""
    G = {}; [G.setdefault(r["key"], []).append(r) for r in X if len(r["q"]) >= 7]; G = {k: v for k, v in G.items() if len(v) >= 6}; L = {}; [L.setdefault((r["key"], len(r["q"])), []).append(r) for v in G.values() for r in v]; used = Counter({k: 0 for k in G}); out = []; bad = Counter()
    while len(out) < n:
        order = sorted(G, key=lambda k: (used[k], rng.random())); z = rng.choice(G[order[0]]); k = next((k for k in order[1:] if (k, len(z["q"])) in L), None)
        if k is None: continue
        x = rng.choice(L[k, len(z["q"])]); ys = [next((y for y in rng.sample(G[r["key"]], min(25, len(G[r["key"]]))) if y["doc"] not in (x["doc"], z["doc"]) and not y["c"] & (x["c"] | z["c"])), None) for r in (x, z)]
        if None in ys:
            q = (z if ys[1] is None else x)["key"]; bad[q] += 1
            if bad[q] > 200: del G[q], used[q]; L = {i: v for i, v in L.items() if i[0] != q}; print("left out, no partner without shared words:", q)
            continue
        used[x["key"]] += 1; used[z["key"]] += 1; out += [dict(own=x, don=z, y=ys[1]), dict(own=z, don=x, y=ys[0])]
    return out, used


@torch.no_grad()
def main():
    t0 = time.time(); model, D, T = tools("cuda"); part, un = split(D); rng = random.Random(1); out = {"unseen_keys": sorted(un)}; print({k: (len(v), len({r['key'] for r in v})) for k, v in part.items()}, "sentences, structures", flush=True)
    for name, n in PARTS:
        X, used = pairs(part["seen" if name == "val" else name], n, rng); big = {}; [big.setdefault(r["key"], []).append(r) for r in part["unseen" if name == "unseen" else "train"]]; test = name in ("seen", "unseen"); J = []
        for i, e in enumerate(X):
            J += [(e["own"]["q"], i, 0), (e["don"]["q"], i, 1)]
            if test:
                bad = {e[k]["text"] for k in e}
                for s, k in ((2, "own"), (3, "don")): J += [(r["q"], i, s) for r in rng.sample([r for r in big[e[k]["key"]] if r["text"] not in bad], NC)]
        J.sort(key=lambda j: len(j[0]) + sum(map(len, X[j[1]]["y"]["Y"]))); acc = torch.zeros(len(X), 4, W, T.Mt.shape[1], device="cuda")
        for b in range(0, len(J), 512):
            S, e, s, i, c, w = [], [], [], [], [], []
            for m, (q, ii, cc) in enumerate(J[b:b + 512]):
                q = list(q)
                for k, y in enumerate(X[ii]["y"]["Y"]): e.append(m); s.append(len(q) - 1); i.append(ii); c.append(cc); w.append(k); q = q + y
                S.append(q)
            m = max(map(len, S)); h = model(torch.tensor([q + [0] * (m - len(q)) for q in S], device="cuda"), return_type=None, stop_at_layer=model.cfg.n_layers); p = T.tags(torch.log_softmax(model.unembed(model.ln_final(h)[e, s]).float(), -1), T.Mt); acc.index_put_(tuple(torch.tensor(v, device="cuda") for v in (i, c, w)), p, accumulate=True)
        ok = torch.zeros(len(X), W, dtype=torch.bool)
        for i, e in enumerate(X): ok[i, :len(e["y"]["Y"])] = True; assert len(e["own"]["q"]) == len(e["don"]["q"]) and e["own"]["key"] != e["don"]["key"] and e["y"]["key"] == e["don"]["key"]
        acc = acc.cpu(); v = sorted(used.values()); print(f"[{name}] {len(X)} swaps, {len(used)} structures, each the donor {v[0]}-{v[-1]} times (median {v[len(v) // 2]}); {len({t for e in X for t in (e['own']['text'], e['don']['text'])})} different contexts, tokens {min(len(e['own']['q']) for e in X)}-{max(len(e['own']['q']) for e in X)}   {time.time() - t0:.0f}s", flush=True)
        out[name] = dict(swaps=[dict(own=e["own"]["q"], don=e["don"]["q"], Y=e["y"]["Y"], text=(e["own"]["text"], e["don"]["text"], e["y"]["text"]), key=(e["own"]["key"], e["don"]["key"])) for e in X], own=acc[:, 0], don=acc[:, 1], like_own=acc[:, 2] / NC if test else None, like_don=acc[:, 3] / NC if test else None, ok=ok)
    torch.save(out, POOL / "struct_equal.pt")


if __name__ == "__main__": main()
