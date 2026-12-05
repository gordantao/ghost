"""Preliminary Results from an existing cross-fit scoring run (raw H).

Everything here runs on the scores CSV plus small cache arrays (no `dyn`), so it is
safe on the 8 GB laptop. Outputs LaTeX-ready numbers (stdout) and figures.

Usage (from big_data_bowl/):
  python analysis-scripts/results_prelim.py runs/bdb2023_2025_e160_cosine/scores \
      data/processed/combined.npz --figs ../methodology/STOR290_Research_Paper_Template/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MIN_HALF = 50      # plays per half for split-half reliability
MIN_SEASON = 100   # plays per season for stability
MIN_TABLE = 200    # plays for the leaderboard
N_BOOT = 500
N_SPLITS = 200


def spearman(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def player_means(df, col='H'):
    return df.groupby('nfl_id')[col].agg(['mean', 'size'])


def split_half_pairs(df, rng):
    half = {}
    for season, games in df.groupby('season').game_id.unique().items():
        g = rng.permutation(games)
        half.update({x: i % 2 for i, x in enumerate(g)})
    h = df.game_id.map(half)
    a, b = player_means(df[h == 0]), player_means(df[h == 1])
    both = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    return both[(both.size_a >= MIN_HALF) & (both.size_b >= MIN_HALF)]


def split_half(df, rng):
    """Per season, random half of the games; correlate player means between halves."""
    half = {}
    for season, games in df.groupby('season').game_id.unique().items():
        g = rng.permutation(games)
        half.update({x: i % 2 for i, x in enumerate(g)})
    h = df.game_id.map(half)
    a, b = player_means(df[h == 0]), player_means(df[h == 1])
    both = a.join(b, lsuffix='_a', rsuffix='_b', how='inner')
    both = both[(both.size_a >= MIN_HALF) & (both.size_b >= MIN_HALF)]
    return both.mean_a.corr(both.mean_b), spearman(both.mean_a, both.mean_b), len(both)


def season_corr(df):
    ps = df.groupby(['nfl_id', 'season']).H.agg(['mean', 'size']).unstack()
    both = ps[(ps['size'] >= MIN_SEASON).all(axis=1)]
    return both['mean'][2021].corr(both['mean'][2022]), len(both), both


def boot_players(a, b, rng, n=N_BOOT):
    """Percentile interval of corr(a, b) resampling players (rows) with replacement."""
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    vals = [np.corrcoef(a[i], b[i])[0, 1] for i in idx]
    return np.percentile(vals, [2.5, 97.5])


def clustered_se(df, col='H'):
    resid = df[col] - df.groupby('nfl_id')[col].transform('mean')
    by_game = resid.groupby([df.nfl_id, df.game_id]).sum()
    g = by_game.groupby(level=0).size()
    n = df.groupby('nfl_id').size()
    sq = (by_game ** 2).groupby(level=0).sum()
    return np.sqrt(sq * g / (g - 1).where(g > 1)) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scores', type=Path)
    ap.add_argument('cache', type=Path)
    ap.add_argument('--figs', type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    args.figs.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.scores / 'play_receiver_scores.csv')
    names = pd.read_csv(args.scores / 'player_scores.csv').set_index('nfl_id').name
    df['season'] = df.game_id.astype(str).str[:4].astype(int)

    # --- distribution
    print('== H distribution (play-receiver)')
    print(f'rows {len(df)}, mean {df.H.mean():.3f}, sd {df.H.std():.3f}, median {df.H.median():.3f}, '
          f'share>0 {(df.H > 0).mean():.3f}, p5/p95 {df.H.quantile(.05):.2f}/{df.H.quantile(.95):.2f}')
    print(df.groupby('group')[['H', 'expected_sep', 'actual_sep', 'H_call']].mean().round(3).to_string())
    q = pd.qcut(df.n_frames, 4)
    print('H by play-length quartile (frames):', df.groupby(q, observed=True).H.mean().round(3).to_dict())

    # --- player level
    pm = player_means(df)
    reg = pm[pm['size'] >= MIN_TABLE]
    print(f'\n== players with >= {MIN_TABLE} plays: {len(reg)}; SD of player mean H {reg["mean"].std():.3f}; '
          f'mean clustered SE {clustered_se(df).reindex(reg.index).mean():.3f}')

    # --- reliability
    reps = [split_half(df, np.random.default_rng(s)) for s in range(N_SPLITS)]
    r = np.mean([x[0] for x in reps]); rho = np.mean([x[1] for x in reps]); n = int(np.mean([x[2] for x in reps]))
    cis = np.array([boot_players(p.mean_a, p.mean_b, np.random.default_rng(100 + s))
                    for s, p in enumerate(split_half_pairs(df, np.random.default_rng(s)) for s in range(20))])
    print(f'\n== split-half (>= {MIN_HALF} plays per half), mean over {N_SPLITS} random game splits: r {r:.3f} '
          f'[{cis[:, 0].mean():.3f}, {cis[:, 1].mean():.3f}] (player bootstrap, averaged), '
          f'range of r {min(x[0] for x in reps):.3f}-{max(x[0] for x in reps):.3f}, Spearman {rho:.3f}, '
          f'~{n} players; Spearman-Brown full-season {2 * r / (1 + r):.3f}')

    # --- stability
    r_s, n_s, both = season_corr(df)
    ci_s = boot_players(both['mean'][2021], both['mean'][2022], rng)
    print(f'\n== 2021 vs 2022 (>= {MIN_SEASON} plays each): r {r_s:.3f} [{ci_s[0]:.3f}, {ci_s[1]:.3f}], players {n_s}')

    # --- raw-separation baseline: residual separation from situation + position group
    z = np.load(args.cache)
    meta = json.loads(args.cache.with_suffix('.json').read_text())
    glob = pd.DataFrame(z['glob'], columns=meta['global_features'])
    glob['game_id'], glob['play_id'] = z['game_id'], z['play_id']
    d = df.merge(glob, on=['game_id', 'play_id'], how='left')
    X = pd.get_dummies(d[meta['global_features'] + ['group']].assign(season=d.season.astype(str)),
                       columns=['group', 'season'], drop_first=True, dtype=float)
    X.insert(0, 'const', 1.0)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), d.actual_sep.to_numpy(), rcond=None)
    d['A_resid'] = d.actual_sep - X.to_numpy() @ beta
    pr = d.groupby('nfl_id').agg(H=('H', 'mean'), A=('actual_sep', 'mean'), A_resid=('A_resid', 'mean'),
                                 n=('H', 'size'))
    pr = pr[pr.n >= MIN_SEASON]
    r2 = 1 - d.A_resid.var() / d.actual_sep.var()
    print(f'\n== baseline (players >= {MIN_SEASON} plays, n={len(pr)}): situation+group explain R2={r2:.3f} of A; '
          f'Spearman(H, A) {spearman(pr.H, pr.A):.3f}, Spearman(H, residual A) {spearman(pr.H, pr.A_resid):.3f}')

    # --- team adjustment (offense team-season)
    teams = []
    for raw in ('data/raw/bdb2023', 'data/raw/bdb2025'):
        teams.append(pd.read_csv(f'{raw}/plays.csv', usecols=['gameId', 'playId', 'possessionTeam']))
    teams = pd.concat(teams).rename(columns={'gameId': 'game_id', 'playId': 'play_id'})
    d = d.merge(teams, on=['game_id', 'play_id'], how='left')
    d['H_team_adj'] = d.H - d.groupby(['possessionTeam', 'season']).H.transform('mean')
    team_share = d.groupby(['possessionTeam', 'season']).H.mean().var() / pm[pm['size'] >= MIN_TABLE]['mean'].var()
    adj = d.groupby('nfl_id').agg(H=('H', 'mean'), H_adj=('H_team_adj', 'mean'), n=('H', 'size'))
    adj = adj[adj.n >= MIN_TABLE]
    print(f'\n== team: var(team-season mean H) / var(player mean H) = {team_share:.2f}; '
          f'Spearman(player H, team-adjusted H) {spearman(adj.H, adj.H_adj):.3f}')

    # --- leaderboard
    se = clustered_se(df)
    grp = df.groupby('nfl_id').group.agg(lambda s: s.mode().iloc[0])
    lb = pd.DataFrame({'name': names, 'group': grp, 'n': pm['size'], 'H': pm['mean'], 'se': se,
                       'H_adj': adj.H_adj}).loc[reg.index].sort_values('H', ascending=False)
    print(f'\n== top and bottom 10 (>= {MIN_TABLE} plays)')
    for part in (lb.head(10), lb.tail(10)):
        for _, row in part.iterrows():
            print(f'  {row["name"]} & {row.group} & {row.n} & {row.H:.3f} & {row.se:.3f} & {row.H_adj:.3f} \\\\')
        print('  --')

    # --- figures
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(reg['mean'], bins=30, color='#4C72B0')
    ax[0].axvline(0, color='k', lw=0.8)
    ax[0].set_xlabel('Player mean $H$ (yards)')
    ax[0].set_ylabel('Players')
    ax[0].set_title(f'(a) Receivers with $\\geq${MIN_TABLE} plays')
    ax[1].scatter(both['mean'][2021], both['mean'][2022], s=10, alpha=0.7, color='#4C72B0')
    lim = [min(both['mean'].min()), max(both['mean'].max())]
    ax[1].plot(lim, lim, color='k', lw=0.8, ls='--')
    ax[1].set_xlabel('Mean $H$, 2021')
    ax[1].set_ylabel('Mean $H$, 2022')
    ax[1].set_title(f'(b) Stability, r = {r_s:.2f} ({n_s} players)')
    fig.tight_layout()
    fig.savefig(args.figs / 'h_distribution_stability.pdf')
    print(f'\nfigure -> {args.figs / "h_distribution_stability.pdf"}')


if __name__ == '__main__':
    main()
