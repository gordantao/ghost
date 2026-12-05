"""Compare nearest-distance H with density H on the same runs: reliability (raw-centered and alignment-adjusted),
play-length growth, signal share, rankings. Usage: python density_compare.py RUN_DIR [RUN_DIR ...]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
pd.set_option('display.width', 220)
snap = pd.read_csv('runs/bdb2023_2025_e160_causal_L0/snap_alignment/snap_alignment_plays.csv',
                   usecols=['game_id', 'play_id', 'nfl_id', 'align', 'lateral'])
snap['lat_bin'] = pd.cut(snap.lateral, [0, 3, 6, 9, 12, 15, 20, 30], include_lowest=True)
COLS = ['H_centered', 'H_dens2_centered', 'H_dens5_centered']

def split_half(p, col, min_plays=150):
    p = p.copy()
    p['k'] = p.groupby('nfl_id').game_id.rank(method='dense').astype(int) % 2
    m = p.groupby(['nfl_id', 'k'])[col].mean().unstack()
    m = m[p.groupby('nfl_id').size().reindex(m.index) >= min_plays]
    r = m[0].corr(m[1])
    return 2 * r / (1 + r)

for run in map(Path, sys.argv[1:]):
    p = pd.read_csv(run / 'scores_v3' / 'play_receiver_scores.csv')
    p = p[p.ran_route].merge(snap, on=['game_id', 'play_id', 'nfl_id'])
    for c in COLS:
        p[c + '_adj'] = p[c] - p.groupby(['group', 'align', 'lat_bin'], observed=True)[c].transform('mean')
    print(f'\n######## {run.name}  ({len(p)} route plays)')
    q = pd.qcut(p.n_frames, 4, labels=False)
    for c in ('H', 'H_dens2', 'H_dens5'):
        sd = p[c].std()
        print(f'{c:8s} raw mean {p[c].mean():+.4f} (sd {sd:.3f}) | by length quarter, in sd units: '
              + ' '.join(f'{v / sd:+.3f}' for v in p.groupby(q)[c].mean())
              + ' | slot-wide gap (WR, centered, sd units): '
              + f"{(p[(p.group=='WR')&(p.align=='slot')][c+'_centered'].mean() - p[(p.group=='WR')&(p.align=='wide')][c+'_centered'].mean()) / p[c+'_centered'].std():+.3f}")
    print('split-half reliability (>=150 route plays):')
    for c in COLS:
        print(f'  {c:18s} centered {split_half(p, c):+.3f} | alignment-adjusted {split_half(p, c + "_adj"):+.3f}')
    s = pd.read_csv(run / 'scores_v3' / 'player_scores.csv')
    s = s[s.n_plays >= 150]
    adj = p.groupby('nfl_id')[[c + '_adj' for c in COLS]].mean()
    s = s.join(adj, on='nfl_id')
    for c in COLS:
        print(f'  {c:18s} players > 2 SE from 0: {(s[c + "_mean"].abs() > 2 * s[c + "_se"]).mean():.3f}')
    print('spearman between metrics (player level, alignment-adjusted):')
    print(s[[c + '_adj' for c in COLS]].corr(method='spearman').round(3).to_string())
    for c in ('H_dens2_centered_adj', 'H_dens5_centered_adj'):
        t = s.sort_values(c, ascending=False)
        print(f'\n{c} top 12:', ', '.join(f'{n} ({g})' for n, g in zip(t.name.head(12), t.group.head(12))))
        print(f'{c} bottom 12:', ', '.join(f'{n} ({g})' for n, g in zip(t.name.tail(12), t.group.tail(12))))
    stars = ['Tyreek Hill', 'Stefon Diggs', 'Brandin Cooks', 'Cooper Kupp', 'Davante Adams', 'Justin Jefferson',
             "Ja'Marr Chase", 'Travis Kelce', 'Mark Andrews', 'Emmanuel Sanders', 'Chris Godwin', 'Deebo Samuel']
    for c in COLS:
        s['r_' + c] = s[c + '_adj'].rank(ascending=False).astype(int)
    print(f'\nrank of {len(s)}, alignment-adjusted:')
    print(s.set_index('name').reindex(stars)[['r_' + c for c in COLS]].to_string())
