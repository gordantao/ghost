"""Does the sigma trend in H_dens survive adjusting for route shape as well as alignment?

Route shape is a model input (the ghost sees the whole offense track), so mean H by route shape is
miscalibration, and players with a consistent route profile would get a consistent, but spurious, score.
Usage (from big_data_bowl): python route_shape.py CACHE SCORES_SUBDIR RUN_DIR [RUN_DIR ...]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option('display.width', 220)
MIN_SEASON, MIN_POOLED, N_BOOT = 80, 150, 300
cache = Path(sys.argv[1])
shape_csv = Path('runs/route_shape.csv')
d = None if shape_csv.exists() else np.load(cache)
length, dyn = (d['length'], d['dyn']) if d is not None else (None, None)                      # dyn [n, T, 23, 7]: x y vx vy a o_sin o_cos
rows = []
for i in range(0 if d is None else len(length)):
    end = int(length[i]) - 1
    tr = dyn[i, :end + 1, :11]                            # offense only
    start, stop = tr[0, :, :2], tr[end, :, :2]
    speed = np.hypot(tr[:, :, 2], tr[:, :, 3]).mean(0)
    out = np.sign(start[:, 1])                            # +1 toward the receiver's own sideline
    out[out == 0] = 1
    for j in range(11):
        rows.append((d['game_id'][i], d['play_id'][i], d['nfl_id'][i, j], stop[j, 0] - start[j, 0],
                     (stop[j, 1] - start[j, 1]) * out[j], stop[j, 0], speed[j]))
del dyn
if d is None:
    shape = pd.read_csv(shape_csv)
else:
    shape = pd.DataFrame(rows, columns=['game_id', 'play_id', 'nfl_id', 'depth', 'outward', 'end_x', 'speed'])
    shape.to_csv(shape_csv, index=False)
snap = pd.read_csv('runs/bdb2023_2025_e160_causal_L0/snap_alignment/snap_alignment_plays.csv',
                   usecols=['game_id', 'play_id', 'nfl_id', 'align', 'lateral'])
snap['lat_bin'] = pd.cut(snap.lateral, [0, 3, 6, 9, 12, 15, 20, 30], include_lowest=True).astype(str)


def onehot(p, cols):
    key = p.groupby(cols, dropna=False, observed=True).ngroup()
    return pd.get_dummies(key, prefix='|'.join(cols), dtype=float)


def residual(p, y, designs):
    X = pd.concat(designs, axis=1).to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ beta


def half_means(p, col, min_plays):
    k = p.groupby('nfl_id').game_id.rank(method='dense').astype(int) % 2
    m = p.groupby([p.nfl_id, k])[col].mean().unstack()
    return m[p.groupby('nfl_id').size().reindex(m.index) >= min_plays].dropna()


def rel(m):
    r = m[0].corr(m[1])
    return 2 * r / (1 + r)


for run in map(Path, sys.argv[3:]):
    p = pd.read_csv(run / sys.argv[2] / 'play_receiver_scores.csv')
    p = p[p.ran_route].merge(snap, on=['game_id', 'play_id', 'nfl_id']).merge(shape, on=['game_id', 'play_id', 'nfl_id'])
    p['season'] = p.game_id // 1_000_000
    p['depth_bin'] = pd.cut(p.depth, [-99, -2, 2, 5, 8, 12, 16, 22, 99]).astype(str)
    p['out_bin'] = pd.cut(p.outward, [-99, -10, -5, -2, 2, 5, 10, 99]).astype(str)
    p['endx_bin'] = pd.cut(p.end_x, [-99, -3, 0, 3, 6, 10, 15, 20, 99]).astype(str)
    p['speed_bin'] = p.groupby('group').speed.transform(lambda s: pd.qcut(s, 5, labels=False)).astype(str)
    sigmas = sorted(float(m.group(1)) for c in p.columns if (m := re.fullmatch(r'H_dens([\d.]+)', c)))
    metrics = ['H'] + [f'H_dens{s:g}' for s in sigmas]
    align_d = [onehot(p, ['group', 'align', 'lat_bin'])]
    shape_d = align_d + [onehot(p, ['group', c]) for c in ('depth_bin', 'out_bin', 'endx_bin', 'speed_bin')]
    print(f'\n######## {run.name}  ({len(p)} route plays)')
    # how much of each centered metric do alignment and route shape explain (play level)?
    rows = []
    rng = np.random.default_rng(0)
    for c in metrics:
        y = p[c + '_centered'].to_numpy()
        p[c + '_al'] = residual(p, y, align_d)
        p[c + '_sh'] = residual(p, y, shape_d)
        r = {'metric': c, 'R2_align': 1 - p[c + '_al'].var() / y.var(), 'R2_align+shape': 1 - p[c + '_sh'].var() / y.var()}
        for suf, lab in (('_al', 'align'), ('_sh', 'align+shape')):
            m = half_means(p, c + suf, MIN_POOLED)
            boot = [rel(m.iloc[rng.integers(0, len(m), len(m))]) for _ in range(N_BOOT)]
            r[f'rel_{lab}'] = rel(m)
            r[f'sd_{lab}'] = np.std(boot)
            by = p.groupby(['nfl_id', 'season']).agg(m=(c + suf, 'mean'), n=(c + suf, 'size')).unstack()
            both = by[(by['n'] >= MIN_SEASON).all(axis=1)]
            r[f'yoy_{lab}'] = both['m'][2021].corr(both['m'][2022])
        rows.append(r)
    print(pd.DataFrame(rows).set_index('metric').round(3).to_string())
    # player-level: does the alignment-only score track the player's route profile?
    prof = p.groupby('nfl_id').agg(n=('H', 'size'), depth=('depth', 'mean'), end_x=('end_x', 'mean'),
                                   speed=('speed', 'mean'), outward=('outward', 'mean'))
    prof = prof[prof.n >= MIN_POOLED]
    al = p.groupby('nfl_id')[[c + '_al' for c in metrics]].mean().reindex(prof.index)
    print('\nplayer-level correlation of the alignment-adjusted score with route profile (>= 150 plays):')
    print(pd.concat([al, prof[['depth', 'end_x', 'speed', 'outward']]], axis=1).corr()
          .loc[[c + '_al' for c in metrics], ['depth', 'end_x', 'speed', 'outward']].round(3).to_string())
