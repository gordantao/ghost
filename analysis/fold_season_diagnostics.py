"""Fold and season diagnostics for a cross-fit scoring run (methodology review #81, #77).

Reads play_receiver_scores.csv (one row per play x receiver, with the fold whose
model scored it) and reports whether H differs by fold model or by season, and how
much fold-centering moves player-level H.

Usage: python fold_season_diagnostics.py runs/<name>/scores/play_receiver_scores.csv [--min-plays 100]
"""
import argparse

import numpy as np
import pandas as pd


def game_clustered(df: pd.DataFrame, by: list[str], col: str = 'H') -> pd.DataFrame:
    """Mean of `col` per group, with an SE that treats games (not plays) as independent."""
    def stats(g: pd.DataFrame) -> pd.Series:
        per_game = g.groupby('game_id')[col].agg(['sum', 'size'])
        mean = per_game['sum'].sum() / per_game['size'].sum()
        # Ratio-estimator SE over games.
        resid = per_game['sum'] - mean * per_game['size']
        n_g = len(per_game)
        se = np.sqrt(n_g / (n_g - 1) * (resid ** 2).sum()) / per_game['size'].sum() if n_g > 1 else np.nan
        return pd.Series({'rows': len(g), 'games': n_g, col: mean, 'se': se})
    return df.groupby(by).apply(stats, include_groups=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('scores')
    ap.add_argument('--min-plays', type=int, default=100)
    args = ap.parse_args()

    df = pd.read_csv(args.scores)
    df['season'] = df.game_id.astype(str).str[:4].astype(int)
    pd.set_option('display.width', 160)
    fmt = lambda x: f'{x:.3f}'

    print('== By fold (game-clustered SE)')
    by_fold = game_clustered(df, ['fold'])
    by_fold['expected_sep'] = df.groupby('fold').expected_sep.mean()
    by_fold['actual_sep'] = df.groupby('fold').actual_sep.mean()
    by_fold['share_2022'] = df.groupby('fold').season.apply(lambda s: (s == 2022).mean())
    by_fold['cover3'] = df.groupby('fold').coverage.apply(lambda s: (s == 'Cover-3').mean())
    print(by_fold.to_string(float_format=fmt))
    # Heterogeneity across folds: chi-square of fold means around the pooled mean.
    pooled = np.average(by_fold.H, weights=1 / by_fold.se ** 2)
    chi2 = (((by_fold.H - pooled) / by_fold.se) ** 2).sum()
    print(f'fold heterogeneity: chi2 = {chi2:.1f} on {len(by_fold) - 1} df; '
          f'range of fold means {by_fold.H.min():.3f}-{by_fold.H.max():.3f}')

    print('\n== By fold x group')
    print(df.pivot_table(index='fold', columns='group', values='H', aggfunc='mean').to_string(float_format=fmt))

    print('\n== By season (game-clustered SE)')
    by_season = game_clustered(df, ['season'])
    by_season['expected_sep'] = df.groupby('season').expected_sep.mean()
    by_season['actual_sep'] = df.groupby('season').actual_sep.mean()
    print(by_season.to_string(float_format=fmt))
    print('\n== By season x group')
    print(df.pivot_table(index='season', columns='group', values='H', aggfunc='mean').to_string(float_format=fmt))
    print('\n== By fold x season')
    print(df.pivot_table(index='fold', columns='season', values='H', aggfunc='mean').to_string(float_format=fmt))

    # Player level: raw mean H vs fold-centered (subtract each fold's mean H, and the
    # fold x group mean as a stricter version).
    df['H_fold_c'] = df.H - df.groupby('fold').H.transform('mean') + df.H.mean()
    df['H_foldgroup_c'] = df.H - df.groupby(['fold', 'group']).H.transform('mean') + df.groupby('group').H.transform('mean')
    players = df.groupby('nfl_id').agg(n=('H', 'size'), H=('H', 'mean'), H_fold_c=('H_fold_c', 'mean'),
                                       H_foldgroup_c=('H_foldgroup_c', 'mean'),
                                       max_fold_share=('fold', lambda f: f.value_counts(normalize=True).iloc[0]))
    players = players[players.n >= args.min_plays]
    print(f'\n== Players with >= {args.min_plays} plays: {len(players)}')
    print(f'max share of plays in one fold: median {players.max_fold_share.median():.2f}, '
          f'p90 {players.max_fold_share.quantile(.9):.2f}')
    for col in ('H_fold_c', 'H_foldgroup_c'):
        shift = (players[col] - players.H).abs()
        rho = players.H.rank().corr(players[col].rank())
        top = lambda s: set(s.nlargest(20).index)
        print(f'{col}: |shift| median {shift.median():.4f}, max {shift.max():.4f}; '
              f'Spearman with raw {rho:.4f}; top-20 overlap {len(top(players.H) & top(players[col]))}/20')
    print(f'player H spread (SD across players): {players.H.std():.3f}')

    # Players in both seasons: season-to-season correlation (stability preview).
    ps = df.groupby(['nfl_id', 'season']).H.agg(['mean', 'size']).unstack()
    both = ps[(ps['size'] >= args.min_plays).all(axis=1)]
    r = both['mean'][2021].corr(both['mean'][2022])
    rho = both['mean'][2021].rank().corr(both['mean'][2022].rank())
    print(f'\n== Players with >= {args.min_plays} plays in both seasons: {len(both)}; '
          f'2021 vs 2022 mean H: Pearson {r:.3f}, Spearman {rho:.3f}')


if __name__ == '__main__':
    main()
