"""Results for the analyses that were pending in the Preliminary Results draft.

Runs on scores CSVs only (plus small cache arrays for the residual-separation baseline),
so it is safe on the 8 GB laptop. Reuses the reliability helpers in results_prelim.py.

Usage (from big_data_bowl/):
  python analysis-scripts/results_pending.py data/processed/combined.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from results_prelim import (MIN_SEASON, MIN_TABLE, boot_players, clustered_se, spearman,  # noqa: E402
                            split_half, split_half_pairs)

N_SPLITS = 100
RUNS = Path('runs')
KEY = ['game_id', 'play_id', 'nfl_id']


def load(path, col='H'):
    df = pd.read_csv(RUNS / path / 'play_receiver_scores.csv')
    df['season'] = df.game_id.astype(str).str[:4].astype(int)
    if col != 'H':
        df = df.rename(columns={'H': 'H_raw', col: 'H'})
    return df


def residual_sep(df, cache):
    z = np.load(cache)
    meta = json.loads(cache.with_suffix('.json').read_text())
    glob = pd.DataFrame(z['glob'], columns=meta['global_features'])
    glob['game_id'], glob['play_id'] = z['game_id'], z['play_id']
    d = df[KEY + ['group', 'season', 'actual_sep']].merge(glob, on=['game_id', 'play_id'], how='left')
    X = pd.get_dummies(d[meta['global_features'] + ['group']].assign(season=d.season.astype(str)),
                       columns=['group', 'season'], drop_first=True, dtype=float)
    X.insert(0, 'const', 1.0)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), d.actual_sep.to_numpy(), rcond=None)
    d['A_resid'] = d.actual_sep - X.to_numpy() @ beta
    return d[KEY + ['A_resid']]


def assess(name, df, resid):
    """Reliability, stability and baseline correlations for column H of df."""
    reps = [split_half(df, np.random.default_rng(s)) for s in range(N_SPLITS)]
    r = np.mean([x[0] for x in reps])
    ci = np.array([boot_players(p.mean_a, p.mean_b, np.random.default_rng(100 + s))
                   for s, p in enumerate(split_half_pairs(df, np.random.default_rng(s)) for s in range(10))])
    ps = df.groupby(['nfl_id', 'season']).H.agg(['mean', 'size']).unstack()
    both = ps[(ps['size'] >= MIN_SEASON).all(axis=1)]
    r_s = both['mean'][2021].corr(both['mean'][2022])
    ci_s = boot_players(both['mean'][2021], both['mean'][2022], np.random.default_rng(0))
    d = df.merge(resid, on=KEY, how='left')
    pr = d.groupby('nfl_id').agg(H=('H', 'mean'), A=('actual_sep', 'mean'), R=('A_resid', 'mean'), n=('H', 'size'))
    pr = pr[pr.n >= MIN_SEASON]
    print(f'{name:28s} mean {df.H.mean():+.3f}  split-half {r:.2f} [{ci[:, 0].mean():.2f}, {ci[:, 1].mean():.2f}] '
          f'SB {2 * r / (1 + r):.2f}  stability {r_s:.2f} [{ci_s[0]:.2f}, {ci_s[1]:.2f}] (n={len(both)})  '
          f'rho(A) {spearman(pr.H, pr.A):+.2f}  rho(A_resid) {spearman(pr.H, pr.R):+.2f} (n={len(pr)})')
    return df.groupby('nfl_id').H.agg(['mean', 'size'])


def leaderboard(df, names, k=10):
    pm = df.groupby('nfl_id').H.agg(['mean', 'size'])
    pm = pm[pm['size'] >= MIN_TABLE]
    se = clustered_se(df).reindex(pm.index)
    grp = df.groupby('nfl_id').group.agg(lambda s: s.mode().iloc[0])
    lb = pd.DataFrame({'name': names, 'group': grp, 'n': pm['size'], 'H': pm['mean'], 'se': se}
                      ).loc[pm.index].sort_values('H', ascending=False)
    lb['rank'] = np.arange(1, len(lb) + 1)
    return lb


def main():
    cache = Path(sys.argv[1])
    base = load('bdb2023_2025_e160_cosine/scores')
    names = pd.read_csv(RUNS / 'bdb2023_2025_e160_cosine/scores/player_scores.csv').set_index('nfl_id').name
    resid = residual_sep(base, cache)
    raw_pm = base.groupby('nfl_id').H.mean()

    print('== reliability and baselines (same criteria as the preliminary draft)')
    assess('cross-fit raw H', base, resid)
    cen = load('bdb2023_2025_e160_cosine/scores_centered', 'H_centered')
    cen_pm = assess('cross-fit centered H', cen, resid)
    assess('cross-fit centered H_within', load('bdb2023_2025_e160_cosine/scores_centered', 'H_within_centered'), resid)
    hold = load('season_holdout_e160_cosine/scores')
    hold_pm = assess('season holdout raw H', hold, resid)
    h20 = load('bdb2023_2025_h20_e160_cosine/scores')
    h20_pm = assess('2.0 s model raw H', h20, resid)
    f20 = load('bdb2023_2025_e160_cosine/scores_first20')
    f20_pm = assess('full model, first 2.0 s', f20, resid)
    routes = load('bdb2023_2025_e160_cosine/scores_routes')
    routes = routes[routes.ran_route]
    assess('cross-fit raw H, route runners', routes, resid)

    print('\n== centered H')
    print('mean by group:', cen.groupby('group').H.mean().round(3).to_dict(),
          '| by fold:', cen.groupby('fold').H.mean().round(3).to_dict())
    big = cen_pm[cen_pm['size'] >= MIN_TABLE].index
    print(f'Spearman(raw, centered) player means (>= {MIN_TABLE} plays, n={len(big)}): '
          f'{spearman(raw_pm[big], cen_pm["mean"][big]):.2f}')
    for g in ('WR', 'TE', 'RB'):
        ids = [i for i in big if (cen[cen.nfl_id == i].group.mode().iloc[0] == g)]
        print(f'  within {g} (n={len(ids)}): {spearman(raw_pm[ids], cen_pm["mean"][ids]):.2f}')
    lb = leaderboard(cen, names)
    print('top 10:'); print(lb.head(10).round(3).to_string())
    print('bottom 10:'); print(lb.tail(10).round(3).to_string())
    for who in ('Stefon Diggs', 'Brandin Cooks', 'Justin Jefferson', "Ja'Marr Chase", 'Cooper Kupp',
                'Davante Adams', 'Tyreek Hill', 'Travis Kelce', 'Deebo Samuel'):
        row = lb[lb.name == who]
        if len(row):
            print(f'  {who}: rank {int(row["rank"].iloc[0])}/{len(lb)}, H {row.H.iloc[0]:+.3f}')

    print('\n== season holdout (each season scored by the model trained on the other)')
    print('mean H by season:', hold.groupby('season').H.mean().round(3).to_dict(),
          '| cross-fit:', base.groupby('season').H.mean().round(3).to_dict())
    m = base.merge(hold[KEY + ['H', 'expected_sep']], on=KEY, suffixes=('', '_hold'))
    print(f'play-level corr(H cross-fit, H holdout) {m.H.corr(m.H_hold):.3f}; '
          f'mean |diff E| {np.abs(m.expected_sep - m.expected_sep_hold).mean():.3f} yd')
    big = hold_pm[hold_pm['size'] >= MIN_TABLE].index
    print(f'Spearman player means holdout vs cross-fit (n={len(big)}): {spearman(hold_pm["mean"][big], raw_pm[big]):.2f}')

    print('\n== 2.0 s horizon: model trained on 20 frames vs full model scored on its first 20')
    m = h20.merge(f20[KEY + ['H', 'expected_sep']], on=KEY, suffixes=('', '_f20')).merge(
        base[KEY + ['n_frames']].rename(columns={'n_frames': 'full_frames'}), on=KEY)
    print(f'pairs {len(m)}; mean H {m.H.mean():+.3f} (2.0 s model) vs {m.H_f20.mean():+.3f} (full model); '
          f'play-level corr {m.H.corr(m.H_f20):.3f}')
    print('by group (2.0 s / full):', m.groupby('group')[['H', 'H_f20']].mean().round(3).to_dict('index'))
    q = pd.qcut(m.full_frames, 4)
    print('by full play-length quartile (2.0 s / full-first-20 / full-whole-play):')
    full_q = base.groupby(pd.qcut(base.n_frames, 4), observed=True).H.mean().round(3).to_list()
    print(m.groupby(q, observed=True)[['H', 'H_f20']].mean().round(3).assign(full_whole_play=full_q).to_string())
    big = h20_pm[h20_pm['size'] >= MIN_TABLE].index.intersection(f20_pm.index)
    print(f'Spearman player means 2.0 s vs full-first-20 (n={len(big)}): '
          f'{spearman(h20_pm["mean"][big], f20_pm["mean"][big]):.2f}; 2.0 s vs raw whole-play: '
          f'{spearman(h20_pm["mean"][big], raw_pm[big]):.2f}')

    print('\n== route runners only')
    print(f'{len(routes)} of {len(base)} pairs ran a route; mean H {routes.H.mean():+.3f}; by group',
          routes.groupby('group').H.mean().round(3).to_dict())


if __name__ == '__main__':
    main()
