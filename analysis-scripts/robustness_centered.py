"""Season-holdout and fixed-horizon checks on the paper's centered scores (final-draft review).

The first versions of both checks compared raw nearest-distance H, whose player-level variation is mostly
model error that centering removes, so agreement there says little about gravity. Here every comparison uses
the centered scores (density at sigma = 1 and 8, and nearest distance), all from `ghost score` at 859ae92.

  season holdout: runs/season_holdout_e160_cosine/scores_v5 (each season scored by the model trained on the
                  other) vs runs/bdb2023_2025_e160_cosine/scores_v5 (cross-fit, same architecture, no causal masks)
  2.0 s horizon:  runs/bdb2023_2025_h20_e160_cosine/scores_v5 (trained and scored on plays cut to 20 frames) vs
                  runs/bdb2023_2025_e160_cosine/scores_first20_v5 (full model, H over its first 20 frames;
                  score_first_frames.py)
Route-run plays only, by the whole-play `ran_route` of the cross-fit scores (the 20-frame cache would apply the
2021 tracking rule at frame 20). Players with >= 150 route plays in both versions.
Usage (from big_data_bowl/): python analysis-scripts/robustness_centered.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from results_prelim import spearman  # noqa: E402

RUNS = Path('runs')
KEY = ['game_id', 'play_id', 'nfl_id']
MIN_PLAYS, N_BOOT = 150, 1000
COLS = {'tight': 'H_dens1', 'broad': 'H_dens8', 'nearest': 'H'}


def load(path):
    return pd.read_csv(RUNS / path / 'play_receiver_scores.csv')


def compare(label, a, b, routes):
    """a, b: scores of the same play-receivers from two models; routes: KEY + ran_route from the cross-fit."""
    m = a.merge(b, on=KEY, suffixes=('_a', '_b')).merge(routes, on=KEY)
    m = m[m.ran_route]
    n = m.groupby('nfl_id').size()
    big = n[n >= MIN_PLAYS].index
    print(f'\n== {label}: {len(m)} route-run play-receivers, {len(big)} players with >= {MIN_PLAYS}')
    rng = np.random.default_rng(0)
    for name, c in COLS.items():
        pa = m.groupby('nfl_id')[f'{c}_centered_a'].mean()[big]
        pb = m.groupby('nfl_id')[f'{c}_centered_b'].mean()[big]
        boot = [spearman(pa.iloc[i], pb.iloc[i]) for i in (rng.integers(0, len(big), len(big)) for _ in range(N_BOOT))]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f'{name:8s} centered: play r {m[f"{c}_centered_a"].corr(m[f"{c}_centered_b"]):.2f}; '
              f'player Spearman {spearman(pa, pb):.2f} [{lo:.2f}, {hi:.2f}]; '
              f'raw mean {m[f"{c}_a"].mean():+.4f} (a) vs {m[f"{c}_b"].mean():+.4f} (b)')


cross = load('bdb2023_2025_e160_cosine/scores_v5')
routes = cross[KEY + ['ran_route']]
keep = KEY + [c for v in COLS.values() for c in (v, f'{v}_centered')]
compare('season holdout (a) vs cross-fit (b)', load('season_holdout_e160_cosine/scores_v5')[keep], cross[keep], routes)
compare('2.0 s model (a) vs full model over its first 2.0 s (b)', load('bdb2023_2025_h20_e160_cosine/scores_v5')[keep],
        load('bdb2023_2025_e160_cosine/scores_first20_v5')[keep], routes)
