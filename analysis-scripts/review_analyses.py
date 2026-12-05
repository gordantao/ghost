"""Analyses requested in the final-draft review: disattenuated correlations, team variance share, outcome check.

CSV-only on a scores_v5 run (route-run plays, centered density scores), plus `glob` from the cache for residual
separation and the raw plays/player_play files for team and targets. Safe on the laptop.
Usage (from big_data_bowl/):
  python analysis-scripts/review_analyses.py RUN/scores_v5 data/processed/combined.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import results_prelim as rp  # noqa: E402

N_BOOT = 1000
MIN_PLAYS = 150   # players in the leaderboard figure
MIN_2022 = 100    # route plays in 2022 for the outcome check (2022 has only nine weeks)
KEY = ['game_id', 'play_id', 'nfl_id']
SCORES = {'tight': 'H_dens1_centered', 'broad': 'H_dens8_centered'}

scores, cache = map(Path, sys.argv[1:3])
df = pd.read_csv(scores / 'play_receiver_scores.csv')
df = df[df.ran_route].copy()
df['season'] = df.game_id // 1_000_000

# residual separation, as in results_final.py
z = np.load(cache)
meta = json.loads(cache.with_suffix('.json').read_text())
glob = pd.DataFrame(z['glob'], columns=meta['global_features'])
glob['game_id'], glob['play_id'] = z['game_id'], z['play_id']
d = df.merge(glob, on=['game_id', 'play_id'], how='inner')
assert len(d) == len(df), f'cache is missing {len(df) - len(d)} scored pairs'
X = pd.get_dummies(d[meta['global_features'] + ['group', 'align']].assign(season=d.season.astype(str)),
                   columns=['group', 'align', 'season'], drop_first=True, dtype=float)
X.insert(0, 'const', 1.0)
beta, *_ = np.linalg.lstsq(X.to_numpy(), d.actual_sep.to_numpy(), rcond=None)
df['sep_resid'] = d.actual_sep.to_numpy() - X.to_numpy() @ beta

teams = pd.concat([pd.read_csv(f'data/raw/{r}/plays.csv', usecols=['gameId', 'playId', 'possessionTeam'])
                   for r in ('bdb2023', 'bdb2025')]).rename(columns={'gameId': 'game_id', 'playId': 'play_id'})
df = df.merge(teams, on=['game_id', 'play_id'], how='left')
COLS = {**SCORES, 'residual separation': 'sep_resid'}


def halves(d, rng):
    """Per-player means of every column in COLS on a random half of each season's games (one split)."""
    games = d[['season', 'game_id']].drop_duplicates()
    games['half'] = games.groupby('season').game_id.transform(lambda g: rng.permutation(len(g)) % 2)
    h = d.merge(games, on=['season', 'game_id'])
    m = h.groupby(['nfl_id', 'half'])[list(COLS.values())].mean().unstack()
    n = h.groupby(['nfl_id', 'half']).size().unstack()
    return m[(n >= rp.MIN_HALF).all(axis=1)]


# --- disattenuated correlations: rho_xy / sqrt(r_x r_y), r = split-half reliability of a half-season mean.
# Pearson throughout (the correction is defined for Pearson). Each bootstrap replicate draws a new game split and
# resamples players, so the interval carries the uncertainty of the reliabilities too.
print('== disattenuated player-level correlations (players with enough plays in both halves)')
PAIRS = [('tight', 'broad'), ('tight', 'residual separation'), ('broad', 'residual separation')]


def disatt(h, a, b):
    ca, cb = COLS[a], COLS[b]
    ra = h[ca][0].corr(h[ca][1])
    rb = h[cb][0].corr(h[cb][1])
    # half-season means on both sides, so the observed correlation pairs with half-season reliabilities
    rho = (h[ca][0].corr(h[cb][1]) + h[ca][1].corr(h[cb][0])) / 2
    return rho, ra, rb, rho / np.sqrt(ra * rb) if ra > 0 and rb > 0 else np.nan


point = {p: np.mean([disatt(halves(df, np.random.default_rng(s)), *p) for s in range(rp.N_SPLITS)], axis=0)
         for p in PAIRS}
boot = {p: [] for p in PAIRS}
for s in range(N_BOOT):
    rng = np.random.default_rng(10_000 + s)
    h = halves(df, rng)
    h = h.iloc[rng.integers(0, len(h), len(h))]
    for p in PAIRS:
        boot[p].append(disatt(h, *p)[3])
n_players = len(halves(df, np.random.default_rng(0)))
for p in PAIRS:
    b = np.array(boot[p])
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    rho, ra, rb, c = point[p]
    print(f'{p[0]:6s} vs {p[1]:20s} cross-half r {rho:+.3f}, reliabilities {ra:.3f} / {rb:.3f}, '
          f'disattenuated {c:+.2f} [{lo:+.2f}, {hi:+.2f}] ({np.isnan(b).mean():.1%} of replicates undefined; '
          f'~{n_players} players)')

# --- team: share of player-season variance explained by team-season, against a permutation null.
print('\n== team-season share of player-season variance (player-seasons with >= 100 route plays)')
ps = df.groupby(['nfl_id', 'season']).agg(team=('possessionTeam', lambda s: s.mode().iloc[0]), n=('H', 'size'),
                                          **{k: (c, 'mean') for k, c in SCORES.items()})
ps = ps[ps.n >= rp.MIN_SEASON].reset_index()
ps['unit'] = ps.team + ps.season.astype(str)


def r2(y, g):
    return 1 - ((y - y.groupby(g).transform('mean')) ** 2).sum() / ((y - y.mean()) ** 2).sum()


rng = np.random.default_rng(0)
for k in SCORES:
    obs = r2(ps[k], ps.unit)
    null = np.array([r2(ps[k], pd.Series(rng.permutation(ps.unit.to_numpy()), index=ps.index)) for _ in range(2000)])
    print(f'{k:6s} R2 on team-season {obs:.3f}; permutation null mean {null.mean():.3f} '
          f'[95% {np.percentile(null, 95):.3f}], p = {(null >= obs).mean():.3f}; excess {obs - null.mean():+.3f} '
          f'({len(ps)} player-seasons, {ps.unit.nunique()} team-seasons)')

# --- outcome check (2022 only: targets and receiving yards per route exist in BDB 2025 player_play.csv)
print('\n== outcome check, 2022 route plays: player-level Spearman with production per route')
pp = pd.read_csv('data/raw/bdb2025/player_play.csv',
                 usecols=['gameId', 'playId', 'nflId', 'wasTargettedReceiver', 'receivingYards'])
pp = pp.rename(columns={'gameId': 'game_id', 'playId': 'play_id', 'nflId': 'nfl_id'})
d22 = df[df.season == 2022].merge(pp, on=KEY, how='left')
assert d22.wasTargettedReceiver.notna().all()
for c in ('wasTargettedReceiver', 'receivingYards', 'sep_resid'):
    # net of group x alignment, like the centered scores
    d22[c] = d22[c].astype(float) - d22.groupby(['group', 'align'])[c].transform('mean')
pm = d22.groupby('nfl_id').agg(n=('H', 'size'), targets=('wasTargettedReceiver', 'mean'),
                               yards=('receivingYards', 'mean'), sep=('sep_resid', 'mean'),
                               **{k: (c, 'mean') for k, c in SCORES.items()})
pm = pm[pm.n >= MIN_2022]
rng = np.random.default_rng(1)
for k in SCORES:
    for o in ('targets', 'yards', 'sep'):
        bs = [rp.spearman(*pm.iloc[i][[k, o]].T.to_numpy()) for i in (rng.integers(0, len(pm), len(pm))
                                                                         for _ in range(N_BOOT))]
        print(f'{k:6s} vs {o:8s} rho {rp.spearman(pm[k], pm[o]):+.3f} '
              f'[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] ({len(pm)} players >= {MIN_2022})')

# --- team-shared share of the reliable variance, free of shared play noise. Teammates are scored on the same
# plays against the same ghosts, so a team R2 on full-season means also counts play-level noise they share.
# Split each season's games in half: cov(own half-A mean, own half-B mean) is a player-season's reliable
# variance, cov(own half-A mean, teammates' half-B mean) the part shared with the offense; the two halves
# never share a play. Ratio averaged over both directions; the interval resamples team-seasons, each replicate
# with a new split.
print('\n== team-shared share of reliable player-season variance (disjoint halves; teammates = same offense-season)')
MIN_PS_HALF = 40
ps_team = df.groupby(['nfl_id', 'season']).possessionTeam.agg(lambda s: s.mode().iloc[0]).rename('team')


def half_season_means(d, rng):
    """Player-season means in each half of the season's games, demeaned, plus teammates' mean in each half."""
    games = d[['season', 'game_id']].drop_duplicates()
    games['half'] = games.groupby('season').game_id.transform(lambda g: rng.permutation(len(g)) % 2)
    h = d.merge(games, on=['season', 'game_id'])
    g = h.groupby(['nfl_id', 'season', 'half'])
    m = g[list(SCORES.values())].mean().unstack()
    n = g.size().unstack()
    m = m[(n >= MIN_PS_HALF).all(axis=1)]
    m.columns = [f'{c}|{half}' for c, half in m.columns]
    m['unit'] = ps_team.reindex(m.index).to_numpy() + m.index.get_level_values('season').astype(str)
    m = m[m.groupby('unit').unit.transform('size') >= 2].copy()      # needs a teammate
    cnt = m.groupby('unit').unit.transform('size')
    for c in SCORES.values():
        for half in (0, 1):
            x = m[f'{c}|{half}'] - m[f'{c}|{half}'].mean()
            m[f'{c}|{half}'], m[f'{c}|mate{half}'] = x, (x.groupby(m.unit).transform('sum') - x) / (cnt - 1)
    return m


def share(m, c):
    own = (m[f'{c}|0'] * m[f'{c}|1']).mean()
    team = ((m[f'{c}|0'] * m[f'{c}|mate1']).mean() + (m[f'{c}|1'] * m[f'{c}|mate0']).mean()) / 2
    return own, team, team / own


for k, c in SCORES.items():
    pts = [share(half_season_means(df, np.random.default_rng(s)), c) for s in range(50)]
    boot = []
    for s in range(N_BOOT // 2):
        rng = np.random.default_rng(20_000 + s)
        m = half_season_means(df, rng)
        units = m.unit.unique()
        pick = rng.choice(units, len(units))
        mb = pd.concat([m[m.unit == u] for u in pick])
        boot.append(share(mb, c)[2])
    own, team, ratio = np.mean(pts, axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    m0 = half_season_means(df, np.random.default_rng(0))
    print(f'{k:6s} own cross-half cov {own:.2e}, teammate cross-half cov {team:+.2e}; team-shared share '
          f'{ratio:+.2f} [{lo:+.2f}, {hi:+.2f}] ({len(m0)} player-seasons, {m0.unit.nunique()} team-seasons, '
          f'>= {MIN_PS_HALF} plays per half)')

# reliability of one player-season mean (the unit of the team R2 above): within-season split-half, Spearman-Brown
for k, c in SCORES.items():
    rs = []
    for s in range(50):
        m = half_season_means(df, np.random.default_rng(s))
        r = m[f'{c}|0'].corr(m[f'{c}|1'])
        rs.append(2 * r / (1 + r))
    print(f'{k:6s} reliability of a player-season mean {np.mean(rs):.2f}')
