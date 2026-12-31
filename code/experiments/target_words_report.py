"""Section 4.4, target side, from the SAVED results of prime_words.py (no model needed): which words of the next sentence carry the CHOICE between the two structures?

    python code/experiments/target_words_report.py [results/rep/joint_final/prime_words.pt]

Section 4.4 shows, for each next sentence alone, log P(word | prime of the same structure) - log P(word | prime of the other structure). A word that both next
sentences share with the same words before it ("The", or "The monk throws") gets the same value with opposite signs in the two panels: that is a difference
between the two sets of primes, not priming, and it cancels in the priming measure of Section 4.1. The measure of Section 4.1 is a choice between the two next
sentences, and on the log-odds scale it is exactly the sum of both panels:

    priming (log odds) = sum over the words of next sentence 0 + sum over the words of next sentence 1

So here the words of both sentences are put into groups, and each group's share of the priming is given: for the real effect, and for what the swap moves.
"""
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]; NAMES = {"AP": "ACT/PAS", "DP": "DO/PO", "GEN": "'s/of"}
# word groups: name -> (word indices in next sentence 0, word indices in next sentence 1); the words are those of the example in the output
GROUPS = {
    "AP": [("The (shared start)", [0], [0]), ("first noun", [1], [1]), ("ACT verb", [2], []), ("PAS is", [], [2]), ("PAS participle", [], [3]), ("PAS by", [], [4]), ("second noun phrase", [3, 4], [5, 6]), ("period", [5], [7])],
    "DP": [("The monk throws (shared start)", [0, 1, 2], [0, 1, 2]), ("first object: its determiner", [3], [3]), ("first object: its noun", [4], [4]), ("DO second object: a", [5], []), ("DO second object: noun", [6], []), ("PO to", [], [5]),
           ("PO the + noun after to", [], [6, 7]), ("period", [7], [8])],
    "GEN": [("The (shared start)", [0], [0]), ("first noun", [1], [1]), ("'s", [2], []), ("of", [], [2]), ("'s: noun after it", [3], []), ("of: the + noun after it", [], [3, 4]), ("is + adjective", [4, 5], [5, 6]), ("period", [6], [7])],
}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/rep/joint_final/prime_words.pt"; O = torch.load(path, map_location="cpu", weights_only=False)
    for (f, src), d in O.items():
        res = d["res"]; n = len(res["clean"][0]); B = torch.randint(n, (4000, n), generator=torch.Generator().manual_seed(0)); W = d["words"]
        def part(key, g0, g1): v = res[key]; return v[0][:, g0].sum(1) + v[1][:, g1].sum(1)                     # per item
        ci = lambda v: (float(v.mean()), *torch.quantile(v[B].mean(1), torch.tensor([.025, .975])).tolist())
        tot = part("clean", list(range(len(W[0]))), list(range(len(W[1])))); rnd = [k for k in res if isinstance(k, tuple) and k[0].startswith("random") and k[1] == "swap"]
        print(f"\n================ {NAMES[f]}, {'natural' if src == 'real' else 'classic'} primes: {n} items. Priming = {tot.mean():+.2f} log odds [{ci(tot)[1]:+.2f}, {ci(tot)[2]:+.2f}]")
        print(f"   next sentences: {' '.join(W[0])}  |  {' '.join(W[1])}")
        print(f"   {'words':34}{'priming (nats)':>24}{'share':>7}{'trained moves':>15}{'random moves':>14}{'whole moves':>13}")
        for name, g0, g1 in GROUPS[f]:
            c = ci(part("clean", g0, g1)); mv = lambda k: float(part(k, g0, g1).mean())
            print(f"   {name:34}{c[0]:+8.2f} [{c[1]:+.2f}, {c[2]:+.2f}]{100 * c[0] / float(tot.mean()):6.0f}%{mv(('rank 64', 'swap')):+15.2f}{sum(mv(k) for k in rnd) / len(rnd):+14.2f}{mv(('whole activation', 'swap')):+13.2f}")
        allw = (list(range(len(W[0]))), list(range(len(W[1])))); mv = lambda k: float(part(k, *allw).mean())
        print(f"   {'all words':34}{float(tot.mean()):+8.2f}{'':17}{100:6.0f}%{mv(('rank 64', 'swap')):+15.2f}{sum(mv(k) for k in rnd) / len(rnd):+14.2f}{mv(('whole activation', 'swap')):+13.2f}")


if __name__ == "__main__": main()
