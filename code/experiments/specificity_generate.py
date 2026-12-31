"""Specificity in written text: does a donor raise ITS OWN structure most, or everything that shares a word or a frame with it?   (Section 3.3 / Figure 4, as a test of what GPT-2 writes)

    python code/experiments/specificity_generate.py [--items 60 --samples 3]      # -> results/sec44/spec/generated.jsonl
    python code/experiments/label_prep.py results/sec44/spec spec                 # chunks for the labeller
    python code/experiments/specificity_report.py

Donors are the template sentences of inventory.py, in kinds that share something with the passive or with the PO:
  "be" family   active, passive, short passive (no by), get-passive, progressive (is + -ing), perfect (has + participle), adjective (is + adjective),
                is + place, by-locative (is sitting by the nun), intransitive                                        GPT-2 continues "The clown ..."
  "give" family DO, PO, for-dative, goal (carries a hat to the station), V NP PP (puts a hat on the table), active (one object)
                                                                                                                     GPT-2 continues "The clown throws ..."
For every donor kind GPT-2 writes after (a) the donor sentence itself as a REAL prime, (b) an intransitive sentence ("The nun sleeps very well again.") that got
the donor's values inside the TRAINED subspace, (c) the same with a RANDOM subspace (draws 21 and 22). The intransitive donor is the control of (b) and (c).
The labeller then says, without knowing the condition, which of these structures each written sentence has. A specific subspace raises the donor's own
structure most; an unspecific one raises, for example, every "is ..." continuation after a passive donor.
"""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prime_positions import ROOT, Model, pick_device      # noqa: E402
from probe import load_probe                               # noqa: E402
from swap_generate import write                            # noqa: E402
from inventory import V, template                          # noqa: E402
FAM = {"be": ["active", "passive", "short passive", "get-passive", "progressive", "perfect", "adjective", "is + place", "by-locative", "intransitive"],
       "give": ["DO", "PO", "for-dative", "goal", "V NP PP (on)", "active"]}
sent = lambda kind, half, i: " ".join(template(kind, half, i))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default=""); ap.add_argument("--items", type=int, default=60); ap.add_argument("--samples", type=int, default=3); ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--families", default="be,give"); ap.add_argument("--batch", type=int, default=240); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results/sec44/spec/generated.jsonl"); a = ap.parse_args()
    dev = pick_device(a.device); torch.set_grad_enabled(False); G = Model(dev); gen = torch.Generator().manual_seed(a.seed)
    rnd = lambda g: torch.linalg.qr(torch.randn(12, 768, 64, generator=torch.Generator().manual_seed(g)))[0].to(dev); S = {"trained": load_probe("joint").to(dev), "random 21": rnd(21), "random 22": rnd(22)}
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); rows = []
    for f in a.families.split(","):
        jobs = []
        for i in range(a.items):
            subj = template("active", 1, i)[0]; start = subj if f == "be" else f"{subj} {V['dat'][1][i % len(V['dat'][1])]}"                # other nouns and verbs than the donors (half 1)
            rec = sent("intransitive", 0, i + 17)                                                                                             # the sentence that receives the donor's values: another item
            for s in range(a.samples):
                jobs.append((dict(cond="none", kind="none", family=f, item=i), None, None, None, start))
                for k in FAM[f]:
                    d = sent(k, 0, i)
                    jobs.append((dict(cond="prime", kind=k, family=f, item=i), d, None, None, start))
                    jobs.append((dict(cond="trained", kind=k, family=f, item=i), rec, d, "trained", start))
                    jobs.append((dict(cond="random", kind=k, family=f, item=i), rec, d, f"random {21 + s % 2}", start))
        print(f"[{f}] {a.items} items, {len(FAM[f])} donor kinds, {len(jobs)} sentences to write; e.g. receiver \"{jobs[2][1]}\", donor \"{jobs[2][2]}\" -> {jobs[2][4]} ...", flush=True)
        def save(part):
            with open(out, "w") as fh: [fh.write(json.dumps(r) + "\n") for r in rows + part]
        rows += write(G, S, jobs, a.steps, a.batch, gen, save)
    print(f"saved {len(rows)} sentences to {out}")


if __name__ == "__main__": main()
