"""Table of anticipatory decisions (paper-tandf/tables/table_anticipation.tex).

(a) test set: share of deliberate waits and gap w.r.t. WTSP of Ours with and without
    the skip action; (b) arrival-time uncertainty (C = 1): value of anticipation, i.e. gap
    without skip minus gap with skip, for Ours (ETAs) and Known (actual arrivals).
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', '..', 'results', 'anticipation')
OUT = os.path.join(RES, 'table_anticipation.tex')


def prep(d):
    m = d.instance.str.extract(r'_(\d+)v(\d+)b_C(\d+)_')
    d['V'], d['B'] = m[0].astype(int), m[1].astype(int)
    d['C'] = m[2].map({'05': 0.5, '1': 1.0, '2': 2.0})
    gap = lambda c: 100 * (d[c] - d.obj_wtsp) / d.obj_wtsp
    d['gap'], d['gap_ns'] = gap('obj'), gap('obj_noskip')
    d['better'], d['better_ns'] = 100 * (d.obj < d.obj_wtsp), 100 * (d.obj_noskip < d.obj_wtsp)
    d['wait'] = 100 * d.skips / d.decisions
    d['val'] = d.gap_ns - d.gap
    if 'obj_known' in d:
        d['val_known'] = gap('obj_known_noskip') - gap('obj_known')
    return d


test = prep(pd.read_csv(os.path.join(RES, 'anticipation_test.csv')))
unc = prep(pd.read_csv(os.path.join(RES, 'anticipation_uncertainty.csv')))

CAPTION = (r'Effects of anticipatory decisions on the test set (a) and under arrival-time uncertainty '
           r'with $C=1$ (b). Wait, Value and Known are defined in Section~\ref{subsec:anticipation}.')

# (a) test set
a = [r'\begin{tabular}[t]{llrrrrr}', r'\multicolumn{7}{l}{(a) Test set}\\', r'\toprule',
     r' & & & \multicolumn{2}{c}{Ours} & \multicolumn{2}{c}{Without skip} \\',
     r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
     r' & & Wait & Gap & \%B & Gap & \%B \\', r'\midrule']
row = lambda lab1, lab2, g: (f'{lab1} & {lab2} & {g.wait.mean():.1f} & {g.gap.mean():.1f} & '
                             f'{g.better.mean():.1f} & {g.gap_ns.mean():.1f} & {g.better_ns.mean():.1f} \\\\')
for i, b in enumerate((5, 10, 15)):
    a.append(row(r'\multirow{3}{*}{Berths}' if i == 0 else '', b, test[test.B == b]))
a.append(r'\cmidrule(lr){1-7}')
for i, c in enumerate((0.5, 1.0, 2.0)):
    a.append(row(r'\multirow{3}{*}{$C$}' if i == 0 else '', f'{c:g}', test[test.C == c]))
a.append(r'\cmidrule(lr){1-7}')
a.append(row('All', '', test))
a += [r'\bottomrule', r'\end{tabular}']

# (b) arrival-time uncertainty
b_ = [r'\begin{tabular}[t]{llrrr}', r'\multicolumn{5}{l}{(b) Arrival-time uncertainty ($C=1$)}\\', r'\toprule',
      r' & & & \multicolumn{2}{c}{Value} \\', r'\cmidrule(lr){4-5}',
      r'$\beta$ & Berths & Wait & Ours & Known \\', r'\midrule']
base = test[test.C == 1.0]
for bi, beta in enumerate((0.0, 1.0, 3.0, 10.0)):
    src = base if beta == 0 else unc[unc.beta == beta]
    for i, nb in enumerate((5, 10, 15)):
        g = src[src.B == nb]
        known = '--' if beta == 0 else f'{g.val_known.mean():.1f}'
        lab = rf'\multirow{{3}}{{*}}{{{beta:g}}}' if i == 0 else ''
        b_.append(f'{lab} & {nb} & {g.wait.mean():.1f} & {g.val.mean():.1f} & {known} \\\\')
    if bi < 3:
        b_.append(r'\cmidrule(lr){1-5}')
b_ += [r'\bottomrule', r'\end{tabular}']

lines = [r'\begin{table}[!t]', r'\tbl{' + CAPTION + '}', r'{\small',
         r'\resizebox{\linewidth}{!}{%'] + a + [r'\hspace{1.5em}'] + b_ + ['}}',
         r'\label{tab:anticipation}', r'\end{table}']
open(OUT, 'w').write('\n'.join(lines) + '\n')
print(open(OUT).read())
