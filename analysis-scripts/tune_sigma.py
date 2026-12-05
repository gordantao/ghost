"""Bandwidth grid for H_dens: pick sigma on 2021, confirm on 2022.

Usage (from the big_data_bowl dir): python tune_sigma.py SCORES_SUBDIR RUN_DIR [RUN_DIR ...]
Every metric is centered (fold, group, frame offset) by `ghost score`, then alignment-adjusted here by
subtracting its (group, alignment, lateral-distance bin) mean. Reliability is odd/even-game split-half
with Spearman-Brown, within one season, over players with >= MIN_SEASON route plays that season.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option('display.width', 220)
MIN_SEASON = 80
MIN_POOLED = 150
N_BOOT = 500
snap = pd.read_csv('runs/bdb2023_2025_e160_causal_L0/snap_alignment/snap_alignment_plays.csv',
                   usecols=['game_id', 'play_id', 'nfl_id', 'align', 'lateral'])
snap['lat_bin'] = pd.cut(snap.lateral, [0, 3, 6, 9, 12, 15, 20, 30], include_lowest=True)


def half_means(p, col, min_plays):
    k = p.groupby('nfl_id').game_id.rank(method='dense').astype(int) % 2
    m = p.groupby([p.nfl_id, k])[col].mean().unstack()
    return m[p.groupby('nfl_id').size().reindex(m.index) >= min_plays].dropna()


def sb(r):
    return 2 * r / (1 + r)


def reliability(m, rng=None):
    if rng is not None:
        m = m.iloc[rng.integers(0, len(m), len(m))]
    return sb(m[0].corr(m[1]))


def paired_bootstrap(label, halves, metrics):
    """Resample players jointly for every metric: is the best one better than its neighbours, or a plateau?"""
    ids = halves['H'].index
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(N_BOOT):
        pick = ids[rng.integers(0, len(ids), len(ids))]
        draws.append({c: sb(halves[c].loc[pick, 0].corr(halves[c].loc[pick, 1])) for c in metrics})
    draws = pd.DataFrame(draws)
    best = draws.mean().idxmax()
    print(f'\n{label} paired bootstrap ({len(ids)} players): best on average {best}; share of draws best / '
          f'gap to {best} with 90% interval:')
    share = draws.idxmax(axis=1).value_counts(normalize=True)
    for c in metrics:
        d = draws[best] - draws[c]
        print(f'  {c:10s} best {share.get(c, 0):.3f} | gap {d.mean():+.3f} [{d.quantile(0.05):+.3f}, {d.quantile(0.95):+.3f}]')


for run in map(Path, sys.argv[2:]):
    p = pd.read_csv(run / sys.argv[1] / 'play_receiver_scores.csv')
    p = p[p.ran_route].merge(snap, on=['game_id', 'play_id', 'nfl_id'])
    p['season'] = p.game_id // 1_000_000
    sigmas = sorted(float(m.group(1)) for c in p.columns if (m := re.fullmatch(r'H_dens([\d.]+)', c)))
    metrics = ['H'] + [f'H_dens{s:g}' for s in sigmas]
    for c in metrics:
        p[c + '_adj'] = p[c + '_centered'] - p.groupby(['group', 'align', 'lat_bin'], observed=True)[
            c + '_centered'].transform('mean')
    q = pd.qcut(p.n_frames, 4, labels=False)
    wr = p[p.group == 'WR']
    print(f'\n######## {run.name}  ({len(p)} route plays; seasons {sorted(p.season.unique())})')
    rows = []
    for c in metrics:
        a = c + '_adj'
        sd = p[c].std()
        halves = {s: half_means(p[p.season == s], a, MIN_SEASON) for s in (2021, 2022)}
        rng = np.random.default_rng(0)
        boot = np.array([reliability(halves[2021], rng) for _ in range(N_BOOT)])
        by_season = p.groupby(['nfl_id', 'season']).agg(m=(a, 'mean'), n=(a, 'size')).unstack()
        both = by_season[(by_season['n'] >= MIN_SEASON).all(axis=1)]
        g = p.groupby(q)[c].mean() / sd
        pooled = half_means(p, a, MIN_POOLED)
        boot_pooled = np.array([reliability(pooled, rng) for _ in range(N_BOOT)])
        rows.append({
            'metric': c,
            'rel_all_adj': reliability(pooled),
            'rel_all_boot_sd': boot_pooled.std(),
            'rel21_c': sb(half_means(p[p.season == 2021], c + '_centered', MIN_SEASON).corr().iloc[0, 1]),
            'rel21_adj': reliability(halves[2021]),
            'rel21_boot_sd': boot.std(),
            'rel22_adj': reliability(halves[2022]),
            'yoy_adj': both['m'][2021].corr(both['m'][2022]),
            'n21/n22/nboth': f'{len(halves[2021])}/{len(halves[2022])}/{len(both)}',
            'len_growth_sd': g.iloc[-1] - g.iloc[0],
            'raw_mean_sd': p[c].mean() / sd,
            'slot_wide_gap_sd': (wr.loc[wr['align'] == 'slot', c + '_centered'].mean()
                                 - wr.loc[wr['align'] == 'wide', c + '_centered'].mean()) / p[c + '_centered'].std(),
        })
    print(pd.DataFrame(rows).set_index('metric').round(3).to_string())
    for label, sub, min_plays in (('2021', p[p.season == 2021], MIN_SEASON), ('both seasons', p, MIN_POOLED)):
        paired_bootstrap(label, {c: half_means(sub, c + '_adj', min_plays) for c in metrics}, metrics)

