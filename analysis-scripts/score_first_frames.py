"""Score an existing cross-fit run over only the first F frames of each play (methodology review #80).

The run's models still see each whole play (offense to the throw, and its
length), but H is averaged over frames 0..F-1 only, on plays lasting at least F
frames. Comparing this with a model trained and scored on a fixed F-frame cache
(make_horizon_cache.py) isolates what knowing the rest of the play, including
when the ball is thrown, does to H over the same frames.

Writes the same columns as `ghost score` (raw and centered nearest-distance and density H), with the
centering cells computed over these plays and frames, so the comparison with the F-frame model can use the
paper's centered density scores. `ran_route` comes from the whole play, as in `ghost score`.

Usage (from the repo root, main code): python score_first_frames.py runs/<run> --frames 20 [--out DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghost.score import (DENSITY_SIGMAS, add_centered, dens_col, density_gravity, fold_batches, frame_arrays,
                         held_out_plays, heliocentricity, load_cross_fit, receiver_rows, snap_alignment,
                         split_label, two_ghosts)
from ghost.train import load_model


def first_frames(batch: dict, frames: int) -> dict:
    return {**batch, 'dyn': batch['dyn'][:, :frames], 'time_mask': batch['time_mask'][:, :frames]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path)
    ap.add_argument('--frames', type=int, default=20)
    ap.add_argument('--samples', type=int, default=16)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    out_dir = args.out or args.runs / f'scores_first{args.frames}'
    F = args.frames

    ckpts, data, dev = load_cross_fit(None, args.runs, 'auto')
    long_enough = (data.length >= F).cpu().numpy()
    rows = []
    per_frame = {k: [] for k in ('H_t', 'H_within_t', *(f'{dens_col(s)}_t' for s in DENSITY_SIGMAS), 'valid')}
    for c in ckpts:
        model, ckpt = load_model(c, dev)
        obs = model.cfg.obs_frames
        plays = held_out_plays(ckpt, data)
        plays = plays[long_enough[plays]]
        for idx, batch, seed in fold_batches(ckpt, data, plays, args.batch_size, dev):
            total, within = two_ghosts(model, batch, args.samples, seed)   # the ghosts see the whole play
            total, within, cut = total[:, :, :F], within[:, :, :F], first_frames(batch, F)
            h, hw = heliocentricity(total, cut, obs), heliocentricity(within, cut, obs)
            cols = {k: v.cpu().numpy() for k, v in h.items() if k != 'H_t'}
            cols['H_within'] = hw['H'].cpu().numpy()
            cols['H_call'] = cols['H'] - cols['H_within']
            cols['align'] = snap_alignment(cut['dyn'][:, 0, :, :2].cpu().numpy(), cut['group'].cpu().numpy())
            h_t, valid = frame_arrays(cut, h['H_t'], obs, F)
            per_frame['H_t'].append(h_t)
            per_frame['valid'].append(valid)
            per_frame['H_within_t'].append(frame_arrays(cut, hw['H_t'], obs, F)[0])
            for sigma in DENSITY_SIGMAS:
                dens, col = density_gravity(total, cut, obs, sigma), dens_col(sigma)
                cols[col] = dens['H'].cpu().numpy()
                per_frame[f'{col}_t'].append(frame_arrays(cut, dens['H_t'], obs, F)[0])
            rows.append(receiver_rows(data, idx, batch, cols).assign(fold=split_label(ckpt)))
        print(f'{c.parent.name}: {len(plays)} plays', flush=True)
    out = pd.concat(rows, ignore_index=True)
    add_centered(out, {k: np.concatenate(v) for k, v in per_frame.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / 'play_receiver_scores.csv', index=False)
    print(f'scored {len(out)} play-receiver pairs over frames < {F} -> {out_dir}')


if __name__ == '__main__':
    torch.set_grad_enabled(False)
    main()
