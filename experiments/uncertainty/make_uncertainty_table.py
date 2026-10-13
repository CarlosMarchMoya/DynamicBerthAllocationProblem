"""
LaTeX table of the arrival-uncertainty experiment (paper_outputs/tables/table_uncertainty.tex, Table 8 of the paper):
a single landscape table with one panel per distribution (rows: vessels x berths
groups and All) and one block of columns per level of uncertainty
(beta = 0 is the original instances, without deviations).
Gap (%) with respect to WTSP on the same realized instance.
Run from the repo root: python experiments/uncertainty/make_uncertainty_table.py
"""
from pathlib import Path

import pandas as pd

KEYS = ["instance", "distribution", "beta"]
BETAS = (1.0, 3.0, 10.0)

df = pd.concat([pd.read_csv("results/uncertainty/results_no_uncertainty.csv").rename(columns={"alpha": "beta"}),
                pd.read_csv("results/uncertainty/results_uncertainty.csv")])
wtsp = df[df.method == "WTSP"][KEYS + ["objective"]].rename(columns={"objective": "wtsp"})
df = df.merge(wtsp, on=KEYS)
df["gap"] = (df.objective / df.wtsp - 1) * 100
df["better"] = (df.objective < df.wtsp) * 100.0


def stats(g, method, with_better=True, decimals=0):
    x = g[g.method == method]
    out = [f"{x.gap.mean():.1f}"]
    if with_better:
        out.append(f"{x.better.mean():.{decimals}f}")
    return out


def row(dist, sel, decimals=0):
    """Cells of one row: beta = 0 (Ours) and, per beta, Ours, retrained and known arrivals.
    Groups have 100 instances, so their percentages are integers; All rows use one decimal."""
    ref = sel(df[df.distribution == "none"])
    cells = stats(ref, "Static", decimals=decimals)
    for beta in BETAS:
        g = sel(df[(df.distribution == dist) & (df.beta == beta)])
        cells += (stats(g, "Static", decimals=decimals) + stats(g, "Uncertain", decimals=decimals)
                  + stats(g, "Static-perfect", with_better=False))
    return " & ".join(cells)


ncols = 2 + 2 + 5 * len(BETAS)
lines = [r"\begin{sidewaystable}",
         r"\tbl{Mean gap (\%) w.r.t. WTSP (Gap) and percentage of instances better than WTSP (\%B) under arrival-time uncertainty, on the test instances with $C=1$. Retrained and Known are defined in Section~\ref{subsec:uncertainty}.}",
         r"{\footnotesize\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{ll" + "rr" + "|rrrrr" * len(BETAS) + "}",
         r"\toprule",
         r" & & \multicolumn{2}{c|}{$\beta = 0$}"
         + "".join(rf" & \multicolumn{{5}}{{c{'|' if k < len(BETAS) - 1 else ''}}}{{$\beta = {a:g}$}}" for k, a in enumerate(BETAS)) + r" \\",
         r" & & \multicolumn{2}{c|}{Ours}"
         + "".join(rf" & \multicolumn{{2}}{{c}}{{Ours}} & \multicolumn{{2}}{{c}}{{Retrained}} & \multicolumn{{1}}{{c{'|' if k < len(BETAS) - 1 else ''}}}{{Known}}" for k in range(len(BETAS))) + r" \\",
         r"Vessels & Berths & Gap & \%B" + r" & Gap & \%B & Gap & \%B & Gap" * len(BETAS) + r" \\"]
for dist in ("normal", "uniform", "skewed"):
    lines += [r"\midrule", rf"\multicolumn{{{ncols}}}{{l}}{{\emph{{{dist.capitalize()} distribution}}}} \\", r"\midrule"]
    for i, v in enumerate((80, 100, 120)):
        for b in (5, 10, 15):
            sel = lambda d, v=v, b=b: d[(d.num_vessels == v) & (d.num_berths == b)]
            lines.append(f"{v if b == 5 else ''} & {b} & {row(dist, sel)} \\\\")
    lines.append(f"All & & {row(dist, lambda d: d, decimals=1)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\label{tab:uncertainty}", r"\end{sidewaystable}"]
Path("paper_outputs/tables").mkdir(parents=True, exist_ok=True)
open("paper_outputs/tables/table_uncertainty.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:12]))
