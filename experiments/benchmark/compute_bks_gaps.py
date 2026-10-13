"""
Gaps of our method (and the baselines) on the DBAP benchmark instances with
respect to the best known upper bounds from the literature.

Fill the columns `UB_literature` (and optionally `LB_literature`) of results/benchmark/benchmark_table.csv (built from
results/benchmark/results_dbap.csv and the GSPP results) and run from the repo root (it also
works with the column empty: UB and gaps are then shown as "--"):
    python experiments/benchmark/compute_bks_gaps.py

Prints the gaps and writes the LaTeX table paper_outputs/tables/table_dbap.tex.
gap(%) = (value - UB_literature) / UB_literature * 100.
"""
from pathlib import Path

import pandas as pd

TABLE = Path("results/benchmark/benchmark_table.csv")
LATEX = Path("paper_outputs/tables/table_dbap.tex")


def fmt_gap(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def main():
    t = pd.read_csv(TABLE)
    t["UB_literature"] = pd.to_numeric(t["UB_literature"], errors="coerce")
    if "LB_literature" not in t.columns:
        t["LB_literature"] = float("nan")
    t["LB_literature"] = pd.to_numeric(t["LB_literature"], errors="coerce")
    missing = t[t["UB_literature"].isna()]["instance"].tolist()
    if missing:
        print(f"[info] UB_literature missing for {len(missing)} instances: gaps shown as '--'")
    for col in ("Ours", "WTSP", "GSPP_best"):
        t[f"gap_{col}"] = (t[col] - t["UB_literature"]) / t["UB_literature"] * 100
    better = t[t["GSPP_best"] < t["UB_literature"]]
    if len(better):
        print("[check] GSPP solution better than the literature UB on:", ", ".join(better["instance"]))
    for col in ("Ours", "WTSP", "GSPP_best"):
        below_lb = t[t[col] < t["LB_literature"]]
        if len(below_lb):
            print(f"[check] {col} below the literature LB (inconsistent objective/format?) on:",
                  ", ".join(below_lb["instance"]))
    below_bound = t[t["UB_literature"] < t["GSPP_bound"]]
    if len(below_bound):
        print("[check] literature UB below the GSPP lower bound (inconsistent objective?) on:",
              ", ".join(below_bound["instance"]))

    print(t[["instance", "UB_literature", "Ours", "gap_Ours", "WTSP", "gap_WTSP",
             "GSPP_best", "gap_GSPP_best", "Ours_time_s"]].round(2).to_string(index=False))
    t["group"] = t["instance"].str.split("-").str[0]
    print("\nMean gap (%) per group:")
    print(t.groupby("group")[["gap_Ours", "gap_WTSP", "gap_GSPP_best", "Ours_time_s"]].mean().round(2).to_string())

    methods = [("Ours", "Ours", "Ours_time_s"), ("WTSP", "WTSP", "WTSP_time_s"),
               ("Gurobi (GSPP)", "GSPP_best", "GSPP_time_s")]
    for _, col, _ in methods:
        t[f"gap_{col}"] = (t[col] - t["UB_literature"]) / t["UB_literature"] * 100

    def fmt_time(x):
        return f"{x:.0f}" if x >= 100 else (f"{x:.1f}" if x >= 0.1 else "$<$0.1")

    header_top = " & ".join([r"\multicolumn{5}{c}{Instance}"]
                            + [rf"\multicolumn{{2}}{{c}}{{{name}}}" for name, _, _ in methods]) + r" \\"
    rules = " ".join([r"\cmidrule(lr){1-5}"]
                     + [rf"\cmidrule(lr){{{6 + 2 * i}-{7 + 2 * i}}}" for i in range(len(methods))])
    header = " & ".join(["Vessels", "Berths", "ID", "UB", "LB"] + ["Gap", "Time (s)"] * len(methods)) + r" \\"
    lines = [
        r"\begin{table}",
        r"\tbl{Gap (\%) w.r.t. the best known upper bound (UB) and computing time (s) on the benchmark instances of \citet{KRAMER2019170}. LB: best known lower bound; \texttt{*}: proven optimal.}",
        r"{\small",
        r"  \begin{tabular}{rrlrr" + "rr" * len(methods) + "}",
        r"    \toprule",
        "    " + header_top,
        "    " + rules,
        "    " + header,
        r"    \midrule",
    ]
    t["instance_id"] = t["instance"].str.split("-").str[1]
    groups = list(t.groupby(["vessels", "berths"], sort=True))
    for gi, ((vessels, berths), g) in enumerate(groups):
        for k, (_, r) in enumerate(g.iterrows()):
            ub = "--" if pd.isna(r.UB_literature) else f"{r.UB_literature:.0f}"
            lb = "--" if pd.isna(r.LB_literature) else f"{r.LB_literature:.0f}"
            first = [rf"\multirow{{{len(g)}}}{{*}}{{{vessels}}}", rf"\multirow{{{len(g)}}}{{*}}{{{berths}}}"] \
                if k == 0 else ["", ""]
            cells = []
            for _, col, tcol in methods:
                star = "*" if col == "GSPP_best" and r.GSPP_status == "OPTIMAL" else ""
                cells += [fmt_gap(r[f"gap_{col}"]) + star, fmt_time(r[tcol])]
            lines.append("    " + " & ".join(first + [r.instance_id, ub, lb] + cells) + r" \\")
        if gi < len(groups) - 1:
            lines.append(r"    \midrule")
    mean_cells = []
    for _, col, tcol in methods:
        mean_cells += [fmt_gap(t[f"gap_{col}"].mean()), fmt_time(t[tcol].mean())]
    lines += [
        r"    \midrule",
        "    " + " & ".join([r"\multicolumn{5}{l}{\textit{Overall Mean}}"] + mean_cells) + r" \\",
        r"    \bottomrule",
        r"  \end{tabular}}",
        r"\label{tab:dbap}",
        r"\end{table}",
    ]
    LATEX.parent.mkdir(parents=True, exist_ok=True)
    LATEX.write_text("\n".join(lines) + "\n")
    print(f"\nSaved {LATEX}")


if __name__ == "__main__":
    main()
