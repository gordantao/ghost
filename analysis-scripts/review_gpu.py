"""GPU checks requested in the final-draft review, on the paper's causal run (e160 causal L0).

1. Density calibration. For every held-out route-run receiver-frame, the rank of the real defender density D_t among
   the K = 16 ghost densities, at sigma = 1 and 8, next to the nearest-defender distance for the same receiver-frames.
   The ghosts are the scored ones: same fold models, same batch seeds as `ghost score`'s own-call ghost.
   For density a real value above every ghost means the ghosts are too loose (the opposite end from distance).
2. Game-state response. On a subsample of held-out plays, regenerate the ghosts with the situation changed
   (down, distance, score) and common random numbers, and report how far the ghost defenders move, how p(call)
   shifts, and how expected density around route runners shifts. The yardstick is two independent draws in the
   same situation. Also the real call mix vs the model's p(call) on real 1st-and-10 and 3rd-and-7+ plays.

Needs the combined branch (causal + density). Usage (from big_data_bowl/, on a GPU node):
  PYTHONPATH=.../ghost_branches/combined/src python analysis-scripts/review_gpu.py RUN_DIR OUT_DIR [PLAYS_PER_FOLD]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghost.calibration import OFFSET_BINS, offset_bin
from ghost.model import future_mask
from ghost.preprocess import DEF, OFF
from ghost.score import (RECEIVER_IDS, defender_density, fold_batches, held_out_plays, load_cross_fit,
                         nearest_defender_distance, receiver_rows)
from ghost.train import load_model

K = 16
SIGMAS = (1, 8)
run_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
plays_per_fold = int(sys.argv[3]) if len(sys.argv) > 3 else 600
max_batches = int(sys.argv[4]) if len(sys.argv) > 4 else None   # smoke test: stop each fold early
out_dir.mkdir(parents=True, exist_ok=True)


def rank_u(ghost, real):
    """ghost [B, K, T, 11], real [B, T, 11] -> u [B, T, 11]: share of ghosts below the real value, ties split."""
    a = real[:, None]
    return ((ghost < a).float() + 0.5 * (ghost == a).float()).mean(1)


def route_grid(batch, rows_ran):
    """[B, 11] True for route runners; `rows_ran` is receiver_rows' ran_route (play-major, then offensive slot)."""
    group = batch['group'][:, OFF]
    ran = torch.zeros_like(group, dtype=torch.bool)
    ran[torch.isin(group, torch.tensor(RECEIVER_IDS, device=group.device))] = torch.from_numpy(rows_ran).to(group.device)
    return ran


def receiver_frames(batch, obs, arrays, ran):
    """Flatten [B, T, 11] arrays to the route-run receiver-frames the model predicts; ran is route_grid."""
    keep = future_mask(batch['time_mask'], obs)[:, :, None] & ran[:, None, :]
    frame = torch.arange(keep.shape[1], device=keep.device)[None, :, None].expand_as(keep)
    return {k: v[keep].cpu().numpy() for k, v in {**arrays, 'frame': frame}.items()}


# global-feature edits for the situation contrasts (scalings from preprocess.encode_globals)
def situation(glob, names, down=None, ytg=None, quarter=None, clock_s=None, off=None, dfn=None):
    g = glob.clone()
    col = {n: i for i, n in enumerate(names)}
    if down is not None:
        g[:, [col[f'down_{d}'] for d in range(1, 5)]] = 0
        g[:, col[f'down_{down}']] = 1
    if ytg is not None:
        g[:, col['yards_to_go']] = ytg / 10
    if quarter is not None:
        g[:, [i for n, i in col.items() if n.startswith('quarter_') and n != 'quarter_clock']] = 0
        g[:, col[f'quarter_{quarter}']] = 1
    if clock_s is not None:
        g[:, col['quarter_clock']] = clock_s / 900
    if off is not None:
        g[:, col['offense_score']], g[:, col['defense_score']] = off / 28, dfn / 28
    return g


SITUATIONS = {
    '1st-and-10': dict(down=1, ytg=10),
    '3rd-and-10': dict(down=3, ytg=10),
    '3rd-and-2': dict(down=3, ytg=2),
    'leading by 14, Q4 5:00': dict(quarter=4, clock_s=300, off=28, dfn=14),
    'trailing by 14, Q4 5:00': dict(quarter=4, clock_s=300, off=14, dfn=28),
}
CONTRASTS = [('down', '1st-and-10', '3rd-and-10'), ('distance', '3rd-and-10', '3rd-and-2'),
             ('score', 'leading by 14, Q4 5:00', 'trailing by 14, Q4 5:00')]

ckpts, data, dev = load_cross_fit(None, run_dir, 'auto')
names, vocab = data.meta['global_features'], data.meta['coverage_vocab']
frames, gs_rows, call_rows = [], [], []
for ckpt_path in ckpts:
    model, ckpt = load_model(ckpt_path, dev)
    obs = model.cfg.obs_frames
    plays = held_out_plays(ckpt, data)
    rng = np.random.default_rng(ckpt['train_config']['seed'])
    sub = set(rng.choice(plays, min(plays_per_fold, len(plays)), replace=False).tolist())
    for n_batch, (idx, batch, seed) in enumerate(fold_batches(ckpt, data, plays, 32, dev)):
        if max_batches is not None and n_batch >= max_batches:
            break
        gen = lambda s=seed: torch.Generator(dev).manual_seed(s)  # noqa: E731
        with torch.no_grad():
            ghosts = model.sample(batch, K, generator=gen())                        # = score's own-call ghost
            offense = batch['dyn'][:, :, OFF, :2]
            real_def = batch['dyn'][:, :, DEF, :2]
            arrays = {'u_near': rank_u(nearest_defender_distance(offense[:, None], ghosts),
                                       nearest_defender_distance(offense, real_def))}
            for s in SIGMAS:
                arrays[f'u_dens{s}'] = rank_u(defender_density(offense[:, None], ghosts, s),
                                              defender_density(offense, real_def, s))
            ran = route_grid(batch, receiver_rows(data, idx, batch, {}).ran_route.to_numpy())
            frames.append(pd.DataFrame(receiver_frames(batch, obs, arrays, ran)))

            # real call vs model p(call) on the real situation, every held-out play
            probs = model.encode(batch)[2].softmax(-1).cpu().numpy()
            call_rows.append(pd.DataFrame(probs, columns=[f'p_{c}' for c in vocab]).assign(
                true=[vocab[c] for c in batch['coverage'].cpu().numpy()],
                **{n: batch['glob'][:, i].cpu().numpy() for i, n in enumerate(names)
                   if n in ('down_1', 'down_3', 'yards_to_go')}))

            pick = torch.tensor([i in sub for i in idx.tolist()], device=dev)
            if not pick.any():
                continue
            b = {k: v[pick] for k, v in batch.items()}
            route = ran[pick]
            fmask = future_mask(b['time_mask'], obs).float()                         # [B, T]
            off_b = b['dyn'][:, :, OFF, :2]
            out = {}
            for name, kw in SITUATIONS.items():
                bb = {**b, 'glob': situation(b['glob'], names, **kw)}
                g = model.sample(bb, K, generator=gen())
                out[name] = {'ghost': g, 'p': model.encode(bb)[2].softmax(-1)}
                for s in SIGMAS:
                    d = defender_density(off_b[:, None], g, s).mean(1)               # [B, T, 11]
                    out[name][f'dens{s}'] = (d * fmask[..., None]).sum(1) / fmask.sum(1)[:, None]
            base = SITUATIONS['1st-and-10']
            noise = model.sample({**b, 'glob': situation(b['glob'], names, **base)}, K, generator=gen(seed + 1))

            def disp(a, c):
                """Per-play mean distance between paired ghost defenders over predicted frames, yards."""
                dist = (a - c).norm(dim=-1).mean(-1).mean(1)                         # [B, T]
                return ((dist * fmask).sum(1) / fmask.sum(1)).cpu().numpy()

            rec_route = route.cpu().numpy()
            for label, a, c in CONTRASTS + [('noise (same situation, new draw)', '1st-and-10', None)]:
                A = out[a]
                C = out[c] if c else {'ghost': noise}
                r = {'contrast': label, 'from': a, 'to': c or a, 'play': idx[pick.cpu().numpy()],
                     'disp': disp(A['ghost'], C['ghost'])}
                if c:
                    for s in SIGMAS:
                        shift = (C[f'dens{s}'] - A[f'dens{s}']).cpu().numpy()           # [B, 11]
                        r[f'dens{s}_shift'] = [x[m].mean() if m.any() else np.nan for x, m in zip(shift, rec_route)]
                    for j, cname in enumerate(vocab):
                        r[f'dp_{cname}'] = (C['p'][:, j] - A['p'][:, j]).cpu().numpy()
                gs_rows.append(pd.DataFrame(r))
    print(f'fold {ckpt["fold"]} done', flush=True)

pd.set_option('display.width', 220)
f = pd.concat(frames, ignore_index=True)
f['offset'] = [OFFSET_BINS[o] for o in offset_bin(f.frame.to_numpy())]
cal = []
for col, label in (('u_near', 'nearest distance'), ('u_dens1', 'density, sigma=1'), ('u_dens8', 'density, sigma=8')):
    for lvl, g in [('all', f)] + list(f.groupby('offset')):
        cal.append({'measure': label, 'offset': lvl, 'n': len(g), 'mean_u': g[col].mean(),
                    'real_below_all': (g[col] == 0).mean(), 'real_above_all': (g[col] == 1).mean(),
                    **{f'rank{r}': (np.floor(g[col] * K + 1e-6) == r).mean() for r in range(K + 1)}})
cal = pd.DataFrame(cal)
cal.to_csv(out_dir / 'density_calibration.csv', index=False)
print(f'\n== calibration, {len(f)} route-run receiver-frames, K={K} (calibrated: 1/{K + 1} = {1 / (K + 1):.3f} each end)')
print(cal[['measure', 'offset', 'n', 'mean_u', 'real_below_all', 'real_above_all']].round(3).to_string(index=False))

gs = pd.concat(gs_rows, ignore_index=True)
gs.to_csv(out_dir / 'game_state_plays.csv', index=False)
print(f'\n== game-state response ({gs.play.nunique()} held-out plays, common random numbers)')
cols = ['disp'] + [f'dens{s}_shift' for s in SIGMAS]
summ = gs.groupby('contrast', sort=False)[cols].agg(['mean', 'std'])
summ[('disp', 'p90')] = gs.groupby('contrast', sort=False).disp.quantile(0.9)
print(summ.round(4).to_string())
dp = gs.dropna(subset=['dp_Cover-3']).groupby('contrast', sort=False)[[c for c in gs if c.startswith('dp_')]].mean()
print('\nmean change in p(call), to minus from:')
print(dp.round(3).to_string())

calls = pd.concat(call_rows, ignore_index=True)
calls.to_csv(out_dir / 'call_probs.csv', index=False)
sit = np.where((calls.down_1 == 1) & (np.isclose(calls.yards_to_go, 1.0)), '1st-and-10',
               np.where((calls.down_3 == 1) & (calls.yards_to_go >= 0.7), '3rd-and-7+', 'other'))
print('\n== real call share vs mean model p(call), on real plays in each situation')
for s in ('1st-and-10', '3rd-and-7+'):
    d = calls[sit == s]
    real = d.true.value_counts(normalize=True).reindex(vocab).fillna(0)
    model_p = d[[f'p_{c}' for c in vocab]].mean().to_numpy()
    print(f'{s} ({len(d)} plays): ' + ', '.join(f'{c} {r:.2f}/{p:.2f}' for c, r, p in zip(vocab, real, model_p)))
