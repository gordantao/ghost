"""Step 0: does pre-snap defensive alignment treat receivers differently, and does alignment explain centered H?

Reads only frame 0 (the snap) of the cache. Joins to a run's scores_v2 play rows (route plays only).
Usage: python snap_alignment.py CACHE RUN_DIR OUT_DIR
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

cache, run, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
d = np.load(cache)
vocab = json.loads(cache.with_suffix('.json').read_text())['group_vocab']
xy = d['dyn'][:, 0, :, :2]                       # [n, 23, 2] at the snap
group, nfl = d['group'], d['nfl_id']
n = len(xy)
off, de = xy[:, :11], xy[:, 11:22]
ball = xy[:, 22]
def_db = group[:, 11:22] == vocab.index('DB')
REC = [vocab.index(g) for g in ('WR', 'TE', 'RB')]

rows = []
for i in range(n):
    oy = off[i, :, 1] - ball[i, 1]
    rec = np.isin(group[i, :11], REC)
    for j in np.where(rec)[0]:
        rx, ry = off[i, j]
        dist = np.hypot(de[i, :, 0] - rx, de[i, :, 1] - ry)
        db = def_db[i]
        side = np.sign(oy[j]) if abs(oy[j]) > 1 else 0
        same_side = rec & (np.sign(oy) == side) & (np.abs(oy) > 1)
        outside = same_side & (np.abs(oy) > abs(oy[j]) + 1)
        lat = abs(oy[j])
        if group[i, j] == vocab.index('RB') and rx < -2:
            align = 'backfield'
        elif lat < 5:
            align = 'tight'
        elif outside.any():
            align = 'slot'
        else:
            align = 'wide'
        deep = db & (de[i, :, 0] - rx >= 8) & (np.abs(de[i, :, 1] - ry) <= 5)
        rows.append((d['game_id'][i], d['play_id'][i], nfl[i, j], vocab[group[i, j]], align, lat,
                     dist.min(), dist[db].min() if db.any() else np.nan, bool(deep.any())))
snap = pd.DataFrame(rows, columns=['game_id', 'play_id', 'nfl_id', 'group', 'align', 'lateral',
                                   'snap_nearest', 'snap_db_cushion', 'safety_over'])
snap['press'] = snap.snap_db_cushion <= 2.0

plays = pd.read_csv(run / 'scores_v2' / 'play_receiver_scores.csv')
plays = plays[plays.ran_route].merge(snap.drop(columns='group'), on=['game_id', 'play_id', 'nfl_id'])
names = pd.read_csv(run / 'scores_v2' / 'player_scores.csv').set_index('nfl_id').name
plays.to_csv(out / 'snap_alignment_plays.csv', index=False)
print(f'{len(plays)} route plays joined')

pd.set_option('display.width', 200)
print('\n== centered H by alignment (play level). A calibrated ghost gives ~0 in every cell, since alignment is an input')
print(plays.groupby(['group', 'align']).agg(n=('H', 'size'), H=('H', 'mean'), H_centered=('H_centered', 'mean'),
      se=('H_centered', lambda s: s.std() / np.sqrt(len(s))), cushion=('snap_db_cushion', 'mean'),
      press=('press', 'mean'), safety_over=('safety_over', 'mean')).round(3).to_string())

# alignment-adjusted pre-snap treatment: residual vs the (group, alignment, lateral-bin) mean
plays['lat_bin'] = pd.cut(plays.lateral, [0, 3, 6, 9, 12, 15, 20, 30], include_lowest=True)
cell = ['group', 'align', 'lat_bin']
for c in ('snap_db_cushion', 'press', 'safety_over', 'H_centered'):
    plays[c + '_adj'] = plays[c].astype(float) - plays.groupby(cell, observed=True)[c].transform(lambda s: s.astype(float).mean())

def split_half(col, min_plays=150):
    p = plays.dropna(subset=[col]).copy()
    p['k'] = p.groupby('nfl_id').game_id.rank(method='dense').astype(int) % 2
    m = p.groupby(['nfl_id', 'k'])[col].mean().unstack()
    keep = p.groupby('nfl_id').size() >= min_plays
    m = m[keep.reindex(m.index).fillna(False)]
    r = m[0].corr(m[1])
    return r, 2 * r / (1 + r), len(m)

print('\n== split-half reliability across players with >= 150 route plays (odd vs even games; Spearman-Brown)')
for c in ('snap_db_cushion_adj', 'press_adj', 'safety_over_adj', 'H_centered', 'H_centered_adj'):
    r, sb, k = split_half(c)
    print(f'{c:22s} r={r:.3f} full-sample reliability={sb:.3f} (players={k})')

pl = plays.groupby('nfl_id').agg(group=('group', 'first'), n=('H', 'size'), slot_share=('align', lambda a: (a == 'slot').mean()),
                                 wide_share=('align', lambda a: (a == 'wide').mean()),
                                 cushion_adj=('snap_db_cushion_adj', 'mean'), press_adj=('press_adj', 'mean'),
                                 safety_over_adj=('safety_over_adj', 'mean'), H_centered=('H_centered', 'mean'),
                                 H_centered_adj=('H_centered_adj', 'mean'))
pl.insert(0, 'name', names.reindex(pl.index))
pl = pl[pl.n >= 150]
pl.to_csv(out / 'snap_alignment_players.csv')
print('\n== player level (>= 150 route plays): correlation with H_centered')
for c in ('slot_share', 'wide_share', 'cushion_adj', 'press_adj', 'safety_over_adj'):
    print(f'{c:16s} spearman {pl[c].corr(pl.H_centered, method="spearman"):+.3f}')
print(f'H_centered vs alignment-adjusted H_centered: spearman {pl.H_centered.corr(pl.H_centered_adj, method="spearman"):.3f}')
stars = ['Tyreek Hill', 'Stefon Diggs', 'Brandin Cooks', 'Cooper Kupp', 'Davante Adams', 'Justin Jefferson',
         "Ja'Marr Chase", 'Travis Kelce', 'Mark Andrews', 'Emmanuel Sanders', 'Chris Godwin', 'Christian Kirk',
         'Tyler Boyd', 'Deebo Samuel']
pl['rank_H'] = pl.H_centered.rank(ascending=False).astype(int)
pl['rank_H_adj'] = pl.H_centered_adj.rank(ascending=False).astype(int)
print(f'\n== named players (rank of {len(pl)})')
print(pl.set_index('name').reindex(stars)[['group', 'n', 'slot_share', 'wide_share', 'cushion_adj', 'press_adj',
      'safety_over_adj', 'H_centered', 'rank_H', 'H_centered_adj', 'rank_H_adj']].round(3).to_string())
for c, lab in (('cushion_adj', 'most extra cushion'), ('safety_over_adj', 'most extra safety shading')):
    print(f'\n{lab}:', ', '.join(f'{r.name} ({getattr(r, c):+.2f})' for r in pl.sort_values(c, ascending=False).head(12).itertuples()))
