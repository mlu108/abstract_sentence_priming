"""Every experiment of the two reports as a list of commands (one GPU each, a few minutes each).

    python code/jobs.py list                 all groups with their jobs
    python code/jobs.py run stats            runs one group, one job after the other
    python code/jobs.py run stats 3          runs only job 3 of a group (for a cluster, see slurm_example.sh)

Run the groups in the order of ORDER. Results go to results/ (ours are already there and are overwritten; `git checkout results` brings them back)."""
import os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; X = "code/experiments"
BASE = {"H3_END": "2", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}                 # H3_END=2: token t of A gets token t of B
TAGS, TRAIN = {"H3_TAGS": "2"}, {"H3_TAGS": "2", "H3_CONTENT": "1"}                         # 22 POS classes; only content words are penalised
FAM, GROUPS4 = ("AP", "DP", "GEN"), ("0,1,2", "3,4,5", "6,7,8", "9,10,11")


def train(name, rank, lam, layers, seed=42): return (TRAIN, f"train_struct.py --data struct_equal.pt --rank {rank} --lam {lam} --layers {layers} --seed {seed} --name {name}")
def perlayer(rank, lam, seed=42): return [train(f"perlayer_r{rank}_l{lam}", rank, lam, g, seed) for g in GROUPS4]
def joint(rank, lam, seed=42): return [train(f"joint_r{rank}_l{lam}", rank, lam, "joint", seed)]
def out(sets, folder, **k): return {"H3_SETS": sets, "H3_OUT": f"results/{folder}", **k}
def rep(m, s, *scripts): return [({**out(s, f"rep/{m}_{s}", H3_MODEL=m), **(TAGS if c.split(".")[0] in ("align_rep", "lex_leak", "content_items") else {}), **({"H3_PART": "0/1"} if c.startswith("content_items") else {}), **({"H3_FAM": c.split()[1]} if c.startswith("abs_prime") else {})}, c) for c in scripts]
ALL = ("align_rep.py", "lex_leak.py", "prime_words.py", "cluster_struct.py", "prime_eq.py", "steer_struct.py --set 1", "heat_eq.py --source classic", "heat_eq.py --source natural")

J = {
    "data":        [({}, "prep_equal.py")],
    "train_joint": joint(64, "0.5"),
    "train_perlayer": perlayer(64, "3"),
    "train_seeds": [j for s in (43, 44) for j in joint(64, "0.5", s) + perlayer(64, "3", s)],
    "train_tuning": [j for r, l in ((64, "1"), (64, "5"), (64, "10"), (32, "1"), (32, "3"), (32, "10")) for j in perlayer(r, l)] + [j for r in (64, 32) for l in ("0.5", "1", "2") if (r, l) != (64, "0.5") for j in joint(r, l)],
    "train_sweep": [j for l in ("0", "0.3", "2", "30") for j in perlayer(64, l)] + [j for l in ("0", "0.1", "0.25", "5", "10") for j in joint(64, l)],
    "layer":       [(TRAIN, "choose_rep.py")],
    "tuning":      [({**TAGS, **out("cw", "cw", H3_PART=f"{i}/3")}, "content_eval.py") for i in range(3)] + [(out("cw", "cw", H3_FAM=f, H3_PART=f"{i}/3"), "abs_cw.py") for f in FAM for i in range(3)],
    "stats":       [({**TAGS, **out("st", "st", H3_PART=f"{i}/5")}, "content_items.py") for i in range(5)] + [({**TAGS, **out("st", "st", H3_FAM=f, H3_PART=f"{i}/5")}, "abs_items.py") for f in FAM for i in range(5)],
    "seeds":       [({**TAGS, **out("st2", "st2", H3_PART="0/1")}, s) for s in ("content_items.py", "effects_items.py")] + [(out("st2", "st2", H3_FAM=f, H3_PART="0/1"), "abs_items.py") for f in FAM],
    "effects":     [({**TAGS, **out("spec", "spec", H3_PART=f"{i}/4")}, "effects_items.py") for i in range(4)],
    "specificity": [({**TAGS, **out("spec", "spec", H3_PART=f"{i}/4")}, "align_rep.py") for i in range(4)],
    "sweep":       [({**TAGS, **out("lam", "lam", H3_PART=f"{i}/4")}, "effects_items.py") for i in range(4)] + [(out("lam", "lam", H3_FAM=f, H3_PART=f"{i}/4"), "abs_items.py") for f in FAM for i in range(4)],
    # leakage, tokens, clusters, control, steering, frames. The steering sets 0 (no steering, real primes), 3 (PCA) and 4 (random) are the same for both models
    "perlayer":    rep("perlayer", "final", *ALL, "steer_struct.py --set 0", "steer_struct.py --set 3", "steer_struct.py --set 4", "gen_frames.py") + rep("perlayer", "finalL", *ALL, "steer_struct.py --set 3", "steer_struct.py --set 4", "abs_prime.py AP", "abs_prime.py DP", "abs_prime.py GEN", "content_items.py") + rep("perlayer", "finals", "prime_eq.py", "lex_leak.py"),
    "joint":       rep("joint", "final", *ALL, "gen_frames.py", "content_items.py") + rep("joint", "finals", "prime_eq.py", "lex_leak.py"),
    "clusters":    [({}, f"cluster_layers.py {p} {i}") for p in ("synth", "abstract", "natural") for i in range(3)],                                              # every layer alone, 3 draws of sentences (Appendix A)
    "cross":       [(out("final", "rep/joint_final", H3_MODEL="joint"), f"steer_cross.py --set {i}") for i in range(4)],                                                # does steering X raise X the most? (Section 4.5)
    "cluster_steer": [(out("final", "steer_cluster", H3_MODEL="joint"), f"steer_cluster.py --job {i}") for i in range(9)],                                             # steering with the clusters (Appendix D), about 10 minutes each
    "curve":       [(out("final", f"rep/{m}_final", H3_MODEL=m), f"steer_curve.py --set {i}") for m, i in (("joint", 0), ("perlayer", 1), ("perlayer", 2), ("perlayer", 3))],                   # effect against steering strength (Appendix C); sets 1-3 = random subspaces, 30 minutes each
    # test of your own probe: MINE=my_probes/joint_r64_l0.5/seed42 python code/jobs.py run mine
    "mine":        [({**TAGS, **out("mine", "mine")}, "content_eval.py")] + [(out("mine", "mine", H3_FAM=f, H3_PART="0/1"), "abs_cw.py") for f in FAM],
    # no GPU: all numbers, tables and figures from results/
    "report":      [({}, "SHARED"), ({}, "stats_random.py > results/numbers/report_significance.txt"), ({}, "stats_seeds.py > results/numbers/report_seeds.txt"), ({}, "tuning_table.py > results/numbers/report_tuning.txt")] + [({}, f"{s}.py {m}" + (f" > results/numbers/report_{m}.txt" if s == "numbers_report" else "")) for m in ("perlayer", "joint") for s in ("numbers_report", "plot_report")] + [({}, "plot_sweep.py > results/numbers/report_sweep.txt"), ({}, "stats_effects.py > results/numbers/report_effects.txt"), ({}, "stats_joint.py > results/numbers/report_joint_against_perlayer.txt"), ({}, "plot_joint.py"), ({}, "plot_curve.py joint > results/numbers/report_curve.txt"), ({}, "plot_cluster_layers.py"), ({}, "plot_cluster_random.py"), ({}, "plot_cross.py > results/numbers/report_cross.txt"), ({}, "plot_steer_cluster.py > results/numbers/report_cluster_steer.txt")],
    "generated":   [({}, f"gen_ci.py {m} > results/numbers/report_gen_{m}.txt") for m in ("perlayer", "joint")] + [(out("final", f"rep/{m}_final"), f"classify_curve.py {i}") for m, i in (("joint", 0), ("perlayer", 1), ("perlayer", 2), ("perlayer", 3))] + [(out("final", "steer_cluster"), f"classify_curve.py {i} points") for i in range(9)],   # needs spaCy; classify_curve needs the texts of `curve` and `cluster_steer`
}
ORDER = "data (optional) | train_joint train_perlayer train_seeds train_tuning train_sweep (optional: our probes are in probes/) | layer tuning stats seeds effects specificity sweep perlayer joint clusters cross cluster_steer curve | generated report"
SHARED = "for t in joint_final perlayer_finalL; do mkdir -p results/rep/$t/steer; for i in 0 3 4; do [ $t$i = perlayer_finalL3 ] || [ $t$i = perlayer_finalL4 ] || cp results/rep/perlayer_final/steer/$i.pt results/rep/perlayer_final/steer/gen_$i.jsonl results/rep/$t/steer/ || exit 1; done; done"


def run(env, cmd):
    if cmd == "SHARED": return subprocess.run(["bash", "-c", SHARED], cwd=ROOT).returncode
    e = {**os.environ, **BASE, **env}
    if "H3_OUT" in e: (ROOT / e["H3_OUT"]).mkdir(parents=True, exist_ok=True)
    (ROOT / "results/numbers").mkdir(parents=True, exist_ok=True); c = cmd.split(); f = None
    if ">" in c: f = open(ROOT / c[-1], "w"); c = c[:-2]
    return subprocess.run([sys.executable, "-u", f"{X}/{c[0]}", *c[1:]], cwd=ROOT, env=e, stdout=f).returncode


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("list", "run") or (a[0] == "run" and (len(a) < 2 or a[1] not in J)): sys.exit(__doc__ + f"\nORDER: {ORDER}\ngroups: {' '.join(J)}")
    if a[0] == "list":
        print("ORDER:", ORDER)
        for g in (a[1:] or J):
            print(f"\n{g}: {len(J[g])} jobs"); [print(f"  {i:2}  " + " ".join(f"{k}={v}" for k, v in e.items()), "python", c) for i, (e, c) in enumerate(J[g])]
        sys.exit()
    T = J[a[1]]; ix = [int(a[2])] if len(a) > 2 else range(len(T)); bad = []
    for i in ix: print(f"\n=== {a[1]} {i}: {T[i][1]}", flush=True); bad += [i] if run(*T[i]) else []
    if bad: sys.exit(f"FAILED jobs of {a[1]}: {bad}")
