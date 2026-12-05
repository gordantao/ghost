"""Reliability of established receiver stats under the paper's protocol, to put gravity's 0.17-0.18 in context.

Same split-half protocol as results_final.py (per season random halves of games, >= 50 route plays per half,
200 splits, player-bootstrap interval) and the same season-to-season stability (>= 100 plays per season).
Targets and yards per route exist only for 2022 (BDB 2025 player_play.csv), so every stat is also shown on
2022 alone, where each half has about half as many plays.
Usage (from big_data_bowl/): python analysis-scripts/reference_reliability.py RUN/scores_v5
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import results_prelim as rp  # noqa: E402

scores = Path(sys.argv[1])
df = pd.read_csv(scores / 'play_receiver_scores.csv')
df = df[df.ran_route].copy()
df['season'] = df.game_id // 1_000_000
pp = pd.read_csv('data/raw/bdb2025/player_play.csv', usecols=['gameId', 'playId', 'nflId', 'wasTargettedReceiver',
                                                              'receivingYards'])
pp = pp.rename(columns={'gameId': 'game_id', 'playId': 'play_id', 'nflId': 'nfl_id'})
df = df.merge(pp, on=['game_id', 'play_id', 'nfl_id'], how='left')
df.loc[df.season == 2021, ['wasTargettedReceiver', 'receivingYards']] = np.nan
df['target'] = df.wasTargettedReceiver.astype(float)
df['yards'] = df.receivingYards.astype(float)


def adjusted(col):
    """Net of position group x alignment at the snap (the gravity scores are centered on these and more)."""
    return df[col] - df.groupby(['season', 'group', 'align'])[col].transform('mean')


df['dens1_adj'] = adjusted('H_dens1')
df['dens8_adj'] = adjusted('H_dens8')
df['sep_adj'] = adjusted('actual_sep')
df['dens8_real_adj'] = adjusted('dens8_actual')
df['target_adj'] = adjusted('target')
df['yards_adj'] = adjusted('yards')

STATS = {
    'Tight gravity (raw)': 'H_dens1',
    'Tight gravity (adj.)': 'dens1_adj',
    'Tight gravity (centered, paper)': 'H_dens1_centered',
    'Broad gravity (raw)': 'H_dens8',
    'Broad gravity (adj.)': 'dens8_adj',
    'Broad gravity (centered, paper)': 'H_dens8_centered',
    'Separation (raw)': 'actual_sep',
    'Separation (adj.)': 'sep_adj',
    'Real density s=8 (adj., no ghost)': 'dens8_real_adj',
    'Targets per route (raw)': 'target',
    'Targets per route (adj.)': 'target_adj',
    'Yards per route (raw)': 'yards',
    'Yards per route (adj.)': 'yards_adj',
}


def reliability(d, col):
    d = d.dropna(subset=[col]).assign(H=lambda x: x[col])
    reps = [rp.split_half(d, np.random.default_rng(s)) for s in range(rp.N_SPLITS)]
    pairs = [rp.split_half_pairs(d, np.random.default_rng(s)) for s in range(20)]
    cis = np.array([rp.boot_players(p.mean_a, p.mean_b, np.random.default_rng(100 + s)) for s, p in enumerate(pairs)])
    return np.mean([x[0] for x in reps]), cis[:, 0].mean(), cis[:, 1].mean(), int(np.mean([x[2] for x in reps]))


rows = []
for label, col in STATS.items():
    rec = {'stat': label}
    if df.loc[df.season == 2021, col].notna().any():
        r, lo, hi, n = reliability(df, col)
        rec.update(both=f'{r:.2f} [{lo:.2f}, {hi:.2f}] ({n})')
        s, ns, _ = rp.season_corr(df.dropna(subset=[col]).assign(H=lambda x: x[col]))
        rec.update(stability=f'{s:.2f} ({ns})')
    r, lo, hi, n = reliability(df[df.season == 2022], col)
    rec.update(only_2022=f'{r:.2f} [{lo:.2f}, {hi:.2f}] ({n})')
    rows.append(rec)
    print(rec, flush=True)

out = pd.DataFrame(rows).fillna('--')
pd.set_option('display.width', 200)
print('\n== split-half r [95% player-bootstrap interval] (players); stability = 2021 vs 2022 correlation (players)')
print(out.to_string(index=False))
out.to_csv(scores / 'reference_reliability.csv', index=False)
