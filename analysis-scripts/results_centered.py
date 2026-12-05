"""Reliability and stability of raw vs group-centered H (play-level centering), same methods as results_prelim.py."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import results_prelim as rp

df = pd.read_csv(sys.argv[1])
df['season'] = df.game_id.astype(str).str[:4].astype(int)
df['H_group_c'] = df.H - df.groupby('group').H.transform('mean')
df['H_foldgroup_c'] = df.H - df.groupby(['fold', 'group']).H.transform('mean')
for col in ('H', 'H_group_c', 'H_foldgroup_c'):
    d = df.assign(H=df[col])
    reps = [rp.split_half(d, np.random.default_rng(s)) for s in range(rp.N_SPLITS)]
    r = np.mean([x[0] for x in reps])
    cis = np.array([rp.boot_players(p.mean_a, p.mean_b, np.random.default_rng(100 + s))
                    for s, p in enumerate(rp.split_half_pairs(d, np.random.default_rng(s)) for s in range(20))])
    r_s, n_s, both = rp.season_corr(d)
    ci_s = rp.boot_players(both['mean'][2021], both['mean'][2022], np.random.default_rng(0))
    print(f'{col}: split-half r {r:.3f} [{cis[:, 0].mean():.3f}, {cis[:, 1].mean():.3f}] SB {2*r/(1+r):.3f}; '
          f'stability r {r_s:.3f} [{ci_s[0]:.3f}, {ci_s[1]:.3f}] n {n_s}')
