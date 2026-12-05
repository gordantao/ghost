"""Reliability and stability of the final metrics, with the same protocol as results_prelim.py.

Route-run plays only, scores centered by fold, position group, alignment at the snap and frame offset
(`ghost score` at d8b604d, cells from route runners). Split-half: per season, a random half of the games; player means with >= 50
plays in each half; mean r over 200 splits; interval = mean of player-bootstrap intervals over 20 splits.
Stability: 2021 vs 2022 means, >= 100 route plays in each season; also split by players who changed team.
Usage (from big_data_bowl/): python analysis-scripts/results_final_reliability.py RUN_DIR [RUN_DIR ...]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import results_prelim as rp  # noqa: E402

teams = pd.concat([pd.read_csv(f'data/raw/{r}/plays.csv', usecols=['gameId', 'playId', 'possessionTeam'])
                   for r in ('bdb2023', 'bdb2025')]).rename(columns={'gameId': 'game_id', 'playId': 'play_id',
                                                                    'possessionTeam': 'off'})
SCORES = os.environ.get('SCORES', 'scores_v5')
for run in map(Path, sys.argv[1:]):
    df = pd.read_csv(run / SCORES / 'play_receiver_scores.csv')
    df = df[df.ran_route].merge(teams, on=['game_id', 'play_id'])
    df['season'] = df.game_id // 1_000_000
    team = df.groupby(['nfl_id', 'season']).off.agg(lambda s: s.mode().iloc[0]).unstack().dropna()
    moved = team[2021] != team[2022]
    print(f'== {run.name}: {len(df)} route plays')
    for col in ('H', 'H_centered', 'H_dens1_centered', 'H_dens8_centered'):
        d = df.assign(H=df[col])
        reps = [rp.split_half(d, np.random.default_rng(s)) for s in range(rp.N_SPLITS)]
        r, n = np.mean([x[0] for x in reps]), np.mean([x[2] for x in reps])
        cis = np.array([rp.boot_players(p.mean_a, p.mean_b, np.random.default_rng(100 + s))
                        for s, p in enumerate(rp.split_half_pairs(d, np.random.default_rng(s)) for s in range(20))])
        r_s, n_s, both = rp.season_corr(d)
        ci_s = rp.boot_players(both['mean'][2021], both['mean'][2022], np.random.default_rng(0))
        mv = moved.reindex(both.index).fillna(False).astype(bool)
        stay = both['mean'][2021][~mv].corr(both['mean'][2022][~mv])
        move = both['mean'][2021][mv].corr(both['mean'][2022][mv])
        print(f'{col:17s} split-half r {r:.3f} [{cis[:, 0].mean():.2f}, {cis[:, 1].mean():.2f}] (~{n:.0f} players) '
              f'SB {2 * r / (1 + r):.3f} | stability r {r_s:.3f} [{ci_s[0]:.2f}, {ci_s[1]:.2f}] n {n_s}; '
              f'same team {stay:.3f} (n {int((~mv).sum())}), changed {move:.3f} (n {int(mv.sum())})')
