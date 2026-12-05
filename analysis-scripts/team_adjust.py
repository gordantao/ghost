"""Is the within-season reliability of wide-bandwidth H_dens team context (scheme, QB, opponents)?

Adds offense-team x season and defense-team x season effects on top of alignment + route shape, and
compares season-to-season stability for players who stayed on one team vs players who changed teams.
An offense effect fitted with the player in it absorbs part of his own gravity (about 4.5 receivers per
team-season), so the `LOO` levels subtract instead the mean of the other receivers' plays on the same
offense and season (the player's own plays left out).
Needs runs/route_shape.csv from route_shape.py.
Usage (from big_data_bowl): python team_adjust.py SCORES_SUBDIR RUN_DIR [RUN_DIR ...]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option('display.width', 220)
MIN_SEASON, MIN_POOLED, N_BOOT = 80, 150, 300
shape = pd.read_csv('runs/route_shape.csv')
teams = pd.concat([pd.read_csv(f'data/raw/{r}/plays.csv', usecols=['gameId', 'playId', 'possessionTeam', 'defensiveTeam'])
                   for r in ('bdb2023', 'bdb2025')]).rename(columns={'gameId': 'game_id', 'playId': 'play_id',
                                                                    'possessionTeam': 'off', 'defensiveTeam': 'dfn'})
snap = pd.read_csv('runs/bdb2023_2025_e160_causal_L0/snap_alignment/snap_alignment_plays.csv',
                   usecols=['game_id', 'play_id', 'nfl_id', 'lateral'])  # align: from the scores
snap['lat_bin'] = pd.cut(snap.lateral, [0, 3, 6, 9, 12, 15, 20, 30], include_lowest=True)


def onehot(p, cols):
    key = p.groupby(cols, dropna=False, observed=True).ngroup()
    return pd.get_dummies(key, prefix='|'.join(cols), dtype=float)


def residual(y, designs):
    X = pd.concat(designs, axis=1).to_numpy()
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def loo_mean(p, col, by):
    """Mean of col over the other receivers' plays in the same `by` cell (the row's own player left out)."""
    cell, own = p.groupby(by)[col], p.groupby(by + ['nfl_id'])[col]
    rest = cell.transform('size') - own.transform('size')
    return ((cell.transform('sum') - own.transform('sum')) / rest.where(rest > 0)).fillna(0.0)


def half_means(p, col, min_plays):
    k = p.groupby('nfl_id').game_id.rank(method='dense').astype(int) % 2
    m = p.groupby([p.nfl_id, k])[col].mean().unstack()
    return m[p.groupby('nfl_id').size().reindex(m.index) >= min_plays].dropna()


def rel(m):
    r = m[0].corr(m[1])
    return 2 * r / (1 + r)


for run in map(Path, sys.argv[2:]):
    p = pd.read_csv(run / sys.argv[1] / 'play_receiver_scores.csv')
    p = (p[p.ran_route].merge(snap, on=['game_id', 'play_id', 'nfl_id']).merge(shape, on=['game_id', 'play_id', 'nfl_id'])
         .merge(teams, on=['game_id', 'play_id']))
    p['season'] = p.game_id // 1_000_000
    p['depth_bin'] = pd.cut(p.depth, [-99, -2, 2, 5, 8, 12, 16, 22, 99])
    p['out_bin'] = pd.cut(p.outward, [-99, -10, -5, -2, 2, 5, 10, 99])
    p['endx_bin'] = pd.cut(p.end_x, [-99, -3, 0, 3, 6, 10, 15, 20, 99])
    p['speed_bin'] = p.groupby('group').speed.transform(lambda s: pd.qcut(s, 5, labels=False))
    # a player's team in a season = the offense on most of his plays; changed = different team in 2021 and 2022
    main = p.groupby(['nfl_id', 'season']).off.agg(lambda s: s.mode().iloc[0]).unstack()
    changed = main.dropna().pipe(lambda t: t[2021] != t[2022])
    sigmas = sorted(float(m.group(1)) for c in p.columns if (m := re.fullmatch(r'H_dens([\d.]+)', c)))
    metrics = ['H'] + [f'H_dens{s:g}' for s in sigmas]
    base = [onehot(p, ['group', 'align', 'lat_bin'])] + [onehot(p, ['group', c]) for c in
                                                          ('depth_bin', 'out_bin', 'endx_bin', 'speed_bin')]
    levels = {'shape': base,
              '+off': base + [onehot(p, ['off', 'season'])],
              '+off+def': base + [onehot(p, ['off', 'season']), onehot(p, ['dfn', 'season'])]}
    print(f'\n######## {run.name}  ({len(p)} route plays; {int(changed.sum())} of {len(changed)} two-season '
          f'players changed teams)')
    rows = []
    rng = np.random.default_rng(0)
    for c in metrics:
        y = p[c + '_centered'].to_numpy()
        r = {'metric': c}
        for lab, des in levels.items():
            col = f'{c}_{lab}'
            p[col] = residual(y, des)
            if lab == 'shape':
                p[f'{c}_+offLOO'] = p[col] - loo_mean(p, col, ['off', 'season'])
                p[f'{c}_+offLOO+def'] = residual(p[f'{c}_+offLOO'].to_numpy(), [onehot(p, ['dfn', 'season'])])
                for loo in ('+offLOO', '+offLOO+def'):
                    r[f'rel_{loo}'] = rel(half_means(p, f'{c}_{loo}', MIN_POOLED))
            m = half_means(p, col, MIN_POOLED)
            r[f'rel_{lab}'] = rel(m)
            if lab == '+off+def':
                r['sd'] = np.std([rel(m.iloc[rng.integers(0, len(m), len(m))]) for _ in range(N_BOOT)])
            by = p.groupby(['nfl_id', 'season']).agg(m=(col, 'mean'), n=(col, 'size')).unstack()
            both = by[(by['n'] >= MIN_SEASON).all(axis=1)]
            r[f'yoy_{lab}'] = both['m'][2021].corr(both['m'][2022])
            if lab == 'shape':
                ch = changed.reindex(both.index).fillna(False).astype(bool)
                r['yoy_stay'] = both['m'][2021][~ch].corr(both['m'][2022][~ch])
                r['yoy_moved'] = both['m'][2021][ch].corr(both['m'][2022][ch])
                r['n_stay/moved'] = f'{int((~ch).sum())}/{int(ch.sum())}'
        r['R2_team'] = 1 - p[f'{c}_+off+def'].var() / p[f'{c}_shape'].var()
        rows.append(r)
    cols = ['rel_shape', 'rel_+off', 'rel_+off+def', 'rel_+offLOO', 'rel_+offLOO+def', 'sd', 'yoy_shape', 'yoy_+off', 'yoy_+off+def',
            'yoy_stay', 'yoy_moved', 'n_stay/moved', 'R2_team']
    print(pd.DataFrame(rows).set_index('metric')[cols].round(3).to_string())
