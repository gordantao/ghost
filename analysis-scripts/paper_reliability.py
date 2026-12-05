"""Reliability of the production metrics (scores_v4: centered by fold, group, alignment, frame offset)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
teams = pd.concat([pd.read_csv(f'data/raw/{r}/plays.csv', usecols=['gameId', 'playId', 'possessionTeam'])
                   for r in ('bdb2023', 'bdb2025')]).rename(columns={'gameId': 'game_id', 'playId': 'play_id', 'possessionTeam': 'off'})
def half(p, c, m):
    k = p.groupby('nfl_id').game_id.rank(method='dense').astype(int) % 2
    h = p.groupby([p.nfl_id, k])[c].mean().unstack()
    return h[p.groupby('nfl_id').size().reindex(h.index) >= m].dropna()
sb = lambda r: 2 * r / (1 + r)
for run in map(Path, sys.argv[1:]):
    p = pd.read_csv(run / 'scores_v4' / 'play_receiver_scores.csv')
    p = p[p.ran_route].merge(teams, on=['game_id', 'play_id'])
    p['season'] = p.game_id // 1_000_000
    main = p.groupby(['nfl_id', 'season']).off.agg(lambda s: s.mode().iloc[0]).unstack().dropna()
    moved = main[2021] != main[2022]
    print(f'== {run.name}  route plays {len(p)}')
    rng = np.random.default_rng(0)
    for c in ('H_centered', 'H_dens1_centered', 'H_dens8_centered'):
        h = half(p, c, 150)
        r = h[0].corr(h[1])
        boot = [sb(b[0].corr(b[1])) for b in (h.iloc[rng.integers(0, len(h), len(h))] for _ in range(1000))]
        by = p.groupby(['nfl_id', 'season']).agg(m=(c, 'mean'), n=(c, 'size')).unstack()
        both = by[(by['n'] >= 80).all(axis=1)]
        mv = moved.reindex(both.index).fillna(False).astype(bool)
        yo = both['m'][2021].corr(both['m'][2022])
        bo = [both['m'].iloc[i][2021].corr(both['m'].iloc[i][2022]) for i in (rng.integers(0, len(both), len(both)) for _ in range(1000))]
        print(f'{c:18s} players {len(h)} half-r {r:.3f} SB {sb(r):.3f} [{np.percentile(boot,2.5):.2f},{np.percentile(boot,97.5):.2f}] | '
              f'yoy n={len(both)} r={yo:.3f} [{np.percentile(bo,2.5):.2f},{np.percentile(bo,97.5):.2f}] stay {both["m"][2021][~mv].corr(both["m"][2022][~mv]):.3f} (n={int((~mv).sum())}) '
              f'moved {both["m"][2021][mv].corr(both["m"][2022][mv]):.3f} (n={int(mv.sum())})')
    q = pd.qcut(p.n_frames, 4, labels=False)
    for c in ('H', 'H_dens1', 'H_dens8'):
        g = p.groupby(q)[c].mean() / p[c].std()
        print(f'  raw {c:8s} mean {p[c].mean():+.4f} sd {p[c].std():.3f}  length quarters (sd units) ' + ' '.join(f'{v:+.3f}' for v in g))
