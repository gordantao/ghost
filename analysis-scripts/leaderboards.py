"""Per-position leaderboards of tight (sigma = 1) and broad (sigma = 8) defender-density gravity for the paper.

Usage (from anywhere):
  python leaderboards.py MAIN_PLAYER_SCORES.csv OTHER_PLAYER_SCORES.csv OUT_TABLE_DIR OUT_FIG_DIR
  python leaderboards.py --replot TABLE_DIR/leaderboards_by_position.csv OUT_FIG_DIR   # figure only, from the table CSV

MAIN is the checkpoint the paper reports (e160 causal L0); OTHER (e160 bidirectional) only supplies a
robustness rank. Players with >= MIN_PLAYS route plays. Values are shown x100: hundredths of an
effective defender beyond what the ghost defense put there.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MIN_PLAYS = 150
MEASURES = {  # key: (column stem, sigma, label, table label, rows shown (top, bottom) per position)
    'tight': ('H_dens1_centered', 1, 'Tight', 'tab:leaders-tight'),
    'broad': ('H_dens8_centered', 8, 'Broad', 'tab:leaders-broad'),
}
SHOW = {'WR': (8, 4), 'TE': (4, 3), 'RB': (4, 3)}
LABEL = {'WR': 'Wide receivers', 'TE': 'Tight ends', 'RB': 'Running backs'}
ACCENT, MUTED, INK, GRID = '#2a6fdb', '#a3a9b3', '#1f2328', '#e6e8eb'


def plot(boards, fig_dir):
    """Caterpillar plots: one row per measure, one panel per position, sorted, 95% intervals."""
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK, 'font.family': 'serif'})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 6.8), sharey='row', gridspec_kw={'width_ratios': [2.0, 1.1, 1.0]})
    for row, (key, (stem, sigma, label, _)) in zip(axes, MEASURES.items()):
        m = boards[key]
        for ax, g in zip(row, SHOW):
            d = m[m.group == g].sort_values('value').reset_index(drop=True)
            sig = (d.lo > 0) | (d.hi < 0)
            x = np.arange(len(d))
            ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
            ax.vlines(x, 100 * d.lo, 100 * d.hi, color=np.where(sig, ACCENT, MUTED), lw=1.0, zorder=2)
            ax.scatter(x, 100 * d.value, s=10, color=np.where(sig, ACCENT, MUTED), edgecolor='white', linewidth=0.5,
                       zorder=3)
            ax.set_title(f'{LABEL[g]} ({len(d)})', fontsize=8, color=INK, loc='left')
            ax.set_xlim(-1, len(d))
            ax.set_xticks([])
            ax.grid(axis='y', color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ('top', 'right', 'bottom'):
                ax.spines[side].set_visible(False)
        row[0].set_ylabel(rf'{label}, $\sigma = {sigma}$ ($\times 100$), 95% CI')
    for ax in axes[1]:
        ax.set_xlabel('players, sorted', color=INK)
    handles = [plt.Line2D([], [], color=c, marker='o', markersize=4, lw=1.0, label=t)
               for c, t in ((ACCENT, '95% interval excludes 0'), (MUTED, 'interval includes 0'))]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fig_dir / 'leaderboard_by_position.pdf')
    fig.savefig(fig_dir / 'leaderboard_by_position.png', dpi=200)


if sys.argv[1] == '--replot':
    table = pd.read_csv(sys.argv[2])
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    plot({k: table[table.measure == k] for k in MEASURES}, Path(sys.argv[3]))
    sys.exit()

main_csv, other_csv, table_dir, fig_dir = map(Path, sys.argv[1:5])
main_all, other_all = pd.read_csv(main_csv), pd.read_csv(other_csv)
main_all = main_all[main_all.n_plays >= MIN_PLAYS].copy()
other_all = other_all[other_all.n_plays >= MIN_PLAYS]
table_dir.mkdir(parents=True, exist_ok=True)
fig_dir.mkdir(parents=True, exist_ok=True)


def tex_num(x):
    for digits in (1, 2, 3):  # an interval end near zero gets more digits, so its sign shows
        s = f'{100 * x:.{digits}f}'
        if s.strip('-0.'):
            break
    return f'${s}$' if s.startswith('-') else s


def tex_name(s):
    return s.replace('&', r'\&')


def ranked(df, col):
    return df.groupby('group')[col].rank(ascending=False, method='min').astype(int)


boards, summaries, tex = {}, {}, []
for key, (stem, sigma, label, tab) in MEASURES.items():
    col, se = f'{stem}_mean', f'{stem}_se'
    m = main_all.copy()
    m['value'], m['se'] = m[col], m[se]
    m['lo'], m['hi'] = m.value - 1.96 * m.se, m.value + 1.96 * m.se
    m['rank'] = ranked(m, col)
    m['rank_other'] = m.nfl_id.map(other_all.assign(r=ranked(other_all, col)).set_index('nfl_id').r)
    other_val = other_all.set_index('nfl_id')[col]
    summary = {}
    for g in SHOW:
        d = m[m.group == g]
        summary[g] = dict(n=len(d), above=int((d.lo > 0).sum()), below=int((d.hi < 0).sum()),
                          rho=d.value.rank().corr(d.nfl_id.map(other_val).rank()))
    boards[key], summaries[key] = m, summary
    sym = rf'\mathbf{{H}}_{{\mathrm{{dens}},{sigma}}}'
    lines = [r'\begin{table}[H]', r'\centering',
             rf'\caption{{{label} defender-density gravity (${sym}$, $\sigma = {sigma}$ yard{"s" if sigma > 1 else ""}): '
             rf'the receivers ranked highest and lowest within each position, among players with at least {MIN_PLAYS} '
             r'route plays. Values are $\times 100$, in hundredths of an effective defender beyond the ghost defense. '
             r'Intervals are 95\%, from game-clustered standard errors. '
             r"``Alt.\ rank'' is the rank under the model without causal masks, and $\rho$ is the Spearman "
             r'correlation between the two rankings.}',
             rf'\label{{{tab}}}', r'\small', r'\begin{tabular}{@{}rlrrcr@{}}', r'\toprule',
             rf'Rank & Receiver & Plays & ${sym}$ & 95\% CI & Alt.\ rank \\']
    for g, (top, bottom) in SHOW.items():
        d = m[m.group == g].sort_values('rank')
        s = summary[g]
        lines += [r'\midrule',
                  rf'\multicolumn{{6}}{{@{{}}l}}{{\textit{{{LABEL[g]}}} ({s["n"]} players; {s["above"]} above and '
                  rf'{s["below"]} below 0; $\rho = {s["rho"]:.2f}$)}} \\']
        for i, part in enumerate((d.head(top), d.tail(bottom))):
            if i:
                lines.append(r'\multicolumn{6}{c}{$\vdots$} \\')
            for r in part.itertuples():
                alt = '--' if pd.isna(r.rank_other) else str(int(r.rank_other))
                lines.append(f'{r.rank} & {tex_name(r.name)} & {r.n_plays} & {tex_num(r.value)} & '
                             f'[{tex_num(r.lo)}, {tex_num(r.hi)}] & {alt} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    tex += lines

n_sig = {k: sum(s['above'] + s['below'] for s in v.values()) for k, v in summaries.items()}
tex += [r'\begin{figure}[H]', r'\centering',
        r'\includegraphics[width=\textwidth]{figures/leaderboard_by_position.pdf}',
        rf'\caption{{Tight ($\sigma = 1$, top row) and broad ($\sigma = 8$, bottom row) defender-density gravity '
        rf'($\times 100$) for every receiver with at least {MIN_PLAYS} route plays, sorted within position, with 95\% '
        r'intervals from game-clustered standard errors. Blue marks intervals that exclude 0 '
        rf'({n_sig["tight"]} and {n_sig["broad"]} of {len(main_all)} players).}}',
        r'\label{fig:leaders}', r'\end{figure}']
(table_dir / 'leaderboards_by_position.tex').write_text('\n'.join(tex) + '\n')

full = pd.concat([b.assign(measure=k)[['measure', 'group', 'rank', 'name', 'n_plays', 'value', 'se', 'lo', 'hi',
                                       'rank_other']] for k, b in boards.items()])
full.sort_values(['measure', 'group', 'rank']).to_csv(table_dir / 'leaderboards_by_position.csv', index=False)

plot(boards, fig_dir)

for key, summary in summaries.items():
    for g, s in summary.items():
        print(f'{key} {g}: {s["n"]} players, {s["above"]} above / {s["below"]} below 0, rank agreement {s["rho"]:.2f}')
