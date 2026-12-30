"""Section 3.5 of both reports from the sweep of lambda -> sweep_joint.tex, sweep_perlayer.tex"""
import csv
E="../results/"; R = list(csv.reader(open(E + "lam/sweep.csv")))[1:]; ST = {r["measure"]: float(r["random mean"]) for r in csv.DictReader(open(E + "st/stats.csv"))}; RN = {r["effect"]: float(r["mean"]) for r in csv.DictReader(open(E + "spec/effects.csv")) if r["subspace"] == "random"}
T = {"joint": (r"""\item \textbf{There is a line, between $\lambda=0.5$ and $0.25$.} Down to $\lambda=0.5$, every step brings in more structure than copying (price 0.3--0.7). From $0.25$ on, it brings in more copying than structure (1.3, then 2.3, then 14.6).
\item \textbf{Our setting, $\lambda=0.5$, is the last one before the line.}
\item \textbf{Without the penalty ($\lambda=0$)} the subspace is almost the whole sentence: 95\% of the structure, but also 89\% of the copying.
\item \textbf{Priming beyond the line:} natural priming gains less than 1 point in every construction. Classic priming keeps growing (ACT/PAS from 15.9 to 27.7 points), but this extra part comes with many content words, so we cannot call it abstract.""",
 r"There is a trade-off with a line. Before it, a weaker penalty buys mostly structure; after it, mostly lexical copying. $\lambda=0.5$ lies just before the line."),
 "perlayer": (r"""\item \textbf{There is a line, at about $\lambda=3$.} Before it, every step brings in more structure than copying (price 0.3 and 0.6). At $\lambda=3$ the two are equal (1.0). From $\lambda=2$ on, every step brings in more copying than structure (1.7 to 3.3).
\item \textbf{Our setting, $\lambda=3$, is on the line.}
\item \textbf{Without the penalty ($\lambda=0$)} the subspaces bring in 94\% of the structure, but also 69\% of the copying.
\item \textbf{Priming beyond the line:} natural ACT/PAS stays at 3.6--4.0 points; natural DO/PO and 's/of gain at most 0.7 and 1.0. Classic DO/PO and 's/of rise above random only beyond the line (from $\lambda=2$), so per-layer training reaches them only together with more copying.""",
 r"There is a trade-off with a line. Before it, a weaker penalty buys mostly structure; after it, mostly lexical copying. $\lambda=3$ lies on the line. There, natural priming is above random in all three constructions, but classic DO/PO and 's/of are not.")}
for md, key, ch in (("joint", "joint", .5), ("perlayer", "sep", 3)):
    o = [r"\subsection{The trade-off: when does more structure mean more copying?}\label{sec:sweep}", r"$\lambda$ controls how strongly the lexical effect is punished. We trained the model with eight values and swapped all 12 layers on the held-out sentences. For every step to the next weaker penalty we ask for its \textbf{price}: how much copying of content words comes in per extra unit of structure. \textbf{Above 1, the step brings in more copying than structure.}",
         r"\fig{sweep}{A: both effects for every $\lambda$; bands are 95\% intervals. B: the same as a trade-off; circle: this report. C, D: priming moved beyond the mean of 20 random subspaces. Shaded: price above 1. Dotted line: this report.}",
         r"\begin{center}\footnotesize\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}cccc|c|ccc|ccc@{}}\toprule", r" & \multicolumn{3}{c|}{\textbf{\% of really reading $B$}} & \textbf{Price of} & \multicolumn{3}{c|}{\textbf{Natural priming (points)}} & \multicolumn{3}{c}{\textbf{Classic priming (points)}}\\", r"$\boldsymbol\lambda$ & structure & content term & copying & \textbf{the step} & ACT/PAS & DO/PO & 's/of & ACT/PAS & DO/PO & 's/of\\\midrule"]
    for r in R:
        if r[0] != key: continue
        c = [f"{float(r[1]):g}", *(f"{float(r[i]):.0f}" for i in (2, 5, 8)), f"{float(r[11]):.1f}" if r[11] else "--", *(f"{float(r[i]) + 0:.1f}" for i in (16, 17, 18, 13, 14, 15))]; c = [q.replace("-0.0", "0.0") if q == "-0.0" else f"${q}$" if q.startswith("-") and q != "--" else q for q in c]
        o.append(" & ".join(r"\textbf{%s}" % q if float(r[1]) == ch else q for q in c) + r"\\")
    o += [r"\midrule Random & " + " & ".join(f"{RN[k]:.0f}" for k in ("structure", "lexical", "copying")) + " & -- & " + " & ".join(f"{ST[f'{s} {f}']:.1f}" for s in ("real", "classic") for f in ("AP", "DP", "GEN")) + r"\\\bottomrule", r"\end{tabular}\tabnote{Rank 64, seed 42. Bold: this report. Random: mean of 20 subspaces.}\end{center}", r"\begin{itemize}", T[md][0],
          r"\item \textbf{Two cautions.} We fixed the rule ``price above 1'' before training the new values of $\lambda$, but after seeing the results of \ifjoint 0.5, 1 and 2\else 1, 3, 5 and 10\fi. And structure cannot exceed 100\%, so the price must rise at some point; the rule shows where, not a sudden change in the model.", r"\end{itemize}", r"\concl{" + T[md][1] + "}"]
    open(f"sweep_{md}.tex", "w").write("\n".join(o) + "\n")
s = open("opening.tex").read(); a = "  \\item \\textbf{Layers:} no single"; b = "  \\item \\textbf{Layers:} the middle"
if "Trade-off" not in s:
    s = s.replace(a, "  \\item \\textbf{Trade-off:} a weaker lexical penalty brings in more structure, but below $\\lambda=0.5$ mostly more copying (Section~\\ref{sec:sweep}).\n" + a).replace(b, "  \\item \\textbf{Trade-off:} a weaker lexical penalty brings in more structure, but below $\\lambda=3$ mostly more copying (Section~\\ref{sec:sweep}).\n" + b); open("opening.tex", "w").write(s)
