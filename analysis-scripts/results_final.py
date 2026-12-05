"""Final Results numbers for the paper (density H at sigma 1 and 8, nearest H for comparison).

Same protocols as results_prelim.py. Input: a scores_v5 run (`ghost score` at d8b604d: route-run plays,
centered by fold, position group, alignment at the snap and frame offset, against route runners) plus the snap-alignment table.
Reads only `glob`, `game_id`, `play_id` from the cache (no `dyn`), so it is safe on the laptop.
Usage (from big_data_bowl/):
  python analysis-scripts/results_final.py RUN/scores_v5 data/processed/combined.npz SNAP_ALIGNMENT_PLAYS.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import results_prelim as rp  # noqa: E402

scores, cache, snap_csv = map(Path, sys.argv[1:4])
METRICS = {'nearest': 'H_centered', 'dens1': 'H_dens1_centered', 'dens8': 'H_dens8_centered'}
df = pd.read_csv(scores / 'play_receiver_scores.csv')
df = df[df.ran_route].copy()
df['season'] = df.game_id // 1_000_000
snap = pd.read_csv(snap_csv, usecols=['game_id', 'play_id', 'nfl_id', 'lateral', 'snap_db_cushion', 'press',
                                      'safety_over'])
snap['lat_bin'] = pd.cut(snap.lateral, [0, 3, 6, 9, 12, 15, 20, 30], include_lowest=True)
df = df.merge(snap, on=['game_id', 'play_id', 'nfl_id'], how='left')
print(f'route plays {len(df)}, players {df.nfl_id.nunique()}')


def reliability(d, col):
    d = d.assign(H=d[col])
    reps = [rp.split_half(d, np.random.default_rng(s)) for s in range(rp.N_SPLITS)]
    r = np.mean([x[0] for x in reps])
    cis = np.array([rp.boot_players(p.mean_a, p.mean_b, np.random.default_rng(100 + s))
                    for s, p in enumerate(rp.split_half_pairs(d, np.random.default_rng(s)) for s in range(20))])
    return r, cis[:, 0].mean(), cis[:, 1].mean(), int(np.mean([x[2] for x in reps]))


# --- raw levels and drift with play length
q = pd.qcut(df.n_frames, 4, labels=False)
print('\n== raw level and drift (mean by play-length quarter, in SDs of the play-level score)')
for lab, c in (('nearest', 'H'), ('dens1', 'H_dens1'), ('dens8', 'H_dens8')):
    sd = df[c].std()
    print(f'{lab:8s} mean {df[c].mean():+.4f} sd {sd:.3f} share>0 {(df[c] > 0).mean():.3f} | quarters '
          + ' '.join(f'{v / sd:+.2f}' for v in df.groupby(q)[c].mean()))
print('quarter edges (frames):', pd.qcut(df.n_frames, 4).cat.categories.tolist())

# --- alignment cells after centering
print('\n== centered means by group x alignment (should be ~0)')
print(df.groupby(['group', 'align'])[list(METRICS.values())].mean().round(4)
      .join(df.groupby(['group', 'align']).size().rename('n')).to_string())

# --- reliability, stability, lateral-split robustness
print('\n== split-half (per season random halves, >= 50 plays per half, 200 splits) and stability (>= 100 plays/season)')
for lab, c in METRICS.items():
    r, lo, hi, n = reliability(df, c)
    lat = df[c] - df.groupby(['fold', 'group', 'align', 'lat_bin'], observed=True)[c].transform('mean')
    r_lat = reliability(df.assign(x=lat), 'x')[0]
    r_s, n_s, both = rp.season_corr(df.assign(H=df[c]))
    ci = rp.boot_players(both['mean'][2021], both['mean'][2022], np.random.default_rng(0))
    print(f'{lab:8s} split-half {r:.3f} [{lo:.2f}, {hi:.2f}] (~{n} players), SB {2 * r / (1 + r):.3f}; '
          f'+lateral split {r_lat:.3f} | stability {r_s:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] ({n_s} players)')

# --- pre-snap treatment, adjusted for group x alignment x lateral split
print('\n== pre-snap treatment (adjusted for group, alignment, lateral split), same split-half protocol')
for c in ('snap_db_cushion', 'press', 'safety_over'):
    v = df[c].astype(float)
    adj = v - v.groupby([df.group, df['align'], df.lat_bin], observed=True).transform('mean')
    d = df.assign(x=adj).dropna(subset=['x'])
    r, lo, hi, n = reliability(d, 'x')
    print(f'{c:16s} split-half {r:.3f} [{lo:.2f}, {hi:.2f}] (~{n} players), SB {2 * r / (1 + r):.3f}')

# --- separation baseline and team
z = np.load(cache)
meta = json.loads(cache.with_suffix('.json').read_text())
glob = pd.DataFrame(z['glob'], columns=meta['global_features'])
glob['game_id'], glob['play_id'] = z['game_id'], z['play_id']
d = df.merge(glob, on=['game_id', 'play_id'], how='left')
X = pd.get_dummies(d[meta['global_features'] + ['group', 'align']].assign(season=d.season.astype(str)),
                   columns=['group', 'align', 'season'], drop_first=True, dtype=float)
X.insert(0, 'const', 1.0)
beta, *_ = np.linalg.lstsq(X.to_numpy(), d.actual_sep.to_numpy(), rcond=None)
d['A_resid'] = d.actual_sep - X.to_numpy() @ beta
teams = pd.concat([pd.read_csv(f'data/raw/{r}/plays.csv', usecols=['gameId', 'playId', 'possessionTeam'])
                   for r in ('bdb2023', 'bdb2025')]).rename(columns={'gameId': 'game_id', 'playId': 'play_id'})
d = d.merge(teams, on=['game_id', 'play_id'], how='left')
print(f'\n== baselines; situation + group + alignment + season explain R2 = {1 - d.A_resid.var() / d.actual_sep.var():.3f} of separation')
for lab, c in METRICS.items():
    pr = d.groupby('nfl_id').agg(H=(c, 'mean'), A=('actual_sep', 'mean'), R=('A_resid', 'mean'), n=(c, 'size'))
    pr = pr[pr.n >= rp.MIN_SEASON]
    d['adj'] = d[c] - d.groupby(['possessionTeam', 'season'])[c].transform('mean')
    pm = d.groupby('nfl_id').agg(H=(c, 'mean'), adj=('adj', 'mean'), n=(c, 'size'))
    pm = pm[pm.n >= rp.MIN_TABLE]
    share = d.groupby(['possessionTeam', 'season'])[c].mean().var() / pm.H.var()
    print(f'{lab:8s} Spearman with separation {rp.spearman(pr.H, pr.A):+.3f}, with residual separation '
          f'{rp.spearman(pr.H, pr.R):+.3f} ({len(pr)} players >= {rp.MIN_SEASON}) | team-season share {share:.2f}, '
          f'Spearman with team-adjusted {rp.spearman(pm.H, pm.adj):.3f} ({len(pm)} players >= {rp.MIN_TABLE})')

pm = d.groupby('nfl_id').agg(**{k: (c, 'mean') for k, c in METRICS.items()}, n=('H', 'size'))
pm = pm[pm.n >= 150]
print('\n== player-level Spearman between metrics (>= 150 plays)')
print(pm[list(METRICS)].rank().corr().round(3).to_string())
