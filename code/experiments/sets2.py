"""Which subspaces a test compares. The environment variable H3_SETS picks the set, H3_MODEL = joint | perlayer the report, PROBES the folder of the probes (default: probes/, the trained ones of this repository)."""
import os, torch
from steer import CODE
KEYS = {"active": "NP V NP", "passive": "NP BE VBN by NP", "DO": "NP V NP NP", "PO": "NP V NP to NP", "'s": "NP V NP 's NP", "of": "NP V NP of NP", "adjective": "NP BE ADJ", "V PP": "NP V PREP NP", "modal": "NP MODAL VB NP", "perfect": "NP HAVE VBN NP", "command": "VB NP PREP NP", "V to V": "NP V to VB NP"}
PROBES = os.environ.get("PROBES", "probes"); OUT = os.environ.get("H3_OUT", "results/other")
MODEL = {"perlayer": "perlayer_r64_l3", "joint": "joint_r64_l0.5"}                 # the two models of the reports
as_dict = lambda u: {l: None if u is None else u[l] for l in range(12)}


def there(name, seed=42): f = CODE / PROBES / name / f"seed{seed}"; return (f / "joint.pt").exists() or all((f / f"layer{l}.pt").exists() for l in range(12))


def load(name, seed=42, dev="cpu"):
    """[12 layers, 768, rank], orthonormal columns"""
    f = CODE / PROBES / name / f"seed{seed}"
    if not there(name, seed) and PROBES != "probes": print(f"note: {name} seed {seed} is not in {PROBES}/, using probes/"); f = CODE / "probes" / name / f"seed{seed}"
    ld = lambda p: torch.load(p, map_location="cpu")["U"]["natural"].to(dev)
    return ld(f / "joint.pt") if (f / "joint.pt").exists() else torch.stack([ld(f / f"layer{l}.pt") for l in range(12)])


def subspaces(dev, only=None):
    """name -> [layers, d, rank], or None = every dimension (the whole representation)"""
    W = os.environ["H3_SETS"]; get = lambda n, s=42: lambda: load(n, s, dev); rnd = lambda g, r=64: lambda: torch.linalg.qr(torch.randn(12, 768, r, generator=torch.Generator().manual_seed(g)))[0].to(dev); whole = lambda: None
    pca = lambda: torch.load(CODE / "probes/pca_r64/pca.pt", map_location="cpu")["U"]["natural"].to(dev); R20 = {f"random {g}": rnd(g) for g in range(21, 41)}
    if W == "st":                                                              # significance tests: 20 random subspaces; "all" = the same models with function words penalised too (they count in the correction for 32 tests)
        F = {"sep all": get("perlayer_allwords_r64_l3"), "sep content": get(MODEL["perlayer"]), "joint all": get("joint_allwords_r64_l0.5"), "joint content": get(MODEL["joint"]), "whole activation": whole} | R20
    elif W == "st2": F = {f"{n} s{q}": get(MODEL[m], q) for q in (43, 44) for n, m in (("sep content", "perlayer"), ("joint content", "joint"))}                # training seeds 43 and 44
    elif W == "spec": F = {"sep content": get(MODEL["perlayer"]), "joint content": get(MODEL["joint"]), "whole activation": whole, "PCA 64": pca} | R20
    elif W == "lam": F = {f"{n} {q}": get(f"{m}_r64_l{q}") for n, m, L in (("sep", "perlayer", ("0", "0.3", "1", "2", "3", "5", "10", "30")), ("joint", "joint", ("0", "0.1", "0.25", "0.5", "1", "2", "5", "10"))) for q in L if there(f"{m}_r64_l{q}")}      # sweep of lambda
    elif W == "cw":                                                            # tuning table
        F = {f"{n} r{r} l{q}": get(f"{m}_r{r}_l{q}") for n, m, L in (("separate", "perlayer", ("1", "3", "5", "10")), ("joint", "joint", ("0.5", "1", "2"))) for r in (64, 32) for q in L if there(f"{m}_r{r}_l{q}")}
        F |= {f"random {r}, draw {g}": rnd(g, r) for r in (64, 32) for g in (21, 22, 23)} | {"whole activation": whole}
    elif W in ("final", "finalL", "finals"):                                   # one report model: all 12 layers | only its strongest layer | every layer alone
        MD = os.environ["H3_MODEL"]; L = int((CODE / f"results/{MD}_layer.txt").read_text()); main = get(MODEL[MD]); one = lambda u, l: torch.cat([torch.zeros_like(u[:l]), u[l:l + 1], torch.zeros_like(u[l + 1:])])      # a zero matrix = this layer is not changed
        M = {"rank 64": main, "PCA 64": pca, "random 64": rnd(21), "random 64, draw 22": rnd(22), "random 64, draw 23": rnd(23)}
        F = M | {"whole activation": whole} if W == "final" else {k: (lambda f=f: one(f(), L)) for k, f in M.items()} | {"whole activation": lambda: one(torch.eye(768, device=dev).repeat(12, 1, 1), L)} if W == "finalL" else {f"layer {l}": (lambda l=l: one(main(), l)) for l in range(12)}
    elif W == "mine": F = {"my probe": lambda: load(CODE / os.path.dirname(os.path.normpath(os.environ["MINE"])), int(os.path.normpath(os.environ["MINE"]).rsplit("seed", 1)[1]), dev), "joint, ours": get(MODEL["joint"]), "per layer, ours": get(MODEL["perlayer"]), "random, draw 21": rnd(21), "random, draw 22": rnd(22), "random, draw 23": rnd(23), "whole activation": whole}      # MINE=my_probes/name/seed42 (python code/jobs.py run mine)
    else: raise ValueError(W)
    if os.environ.get("H3_PART") and not W.startswith("final"): i, n = map(int, os.environ["H3_PART"].split("/")); F = dict(list(F.items())[i::n])
    return {k: f() for k, f in F.items() if only is None or k in only}
