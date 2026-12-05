"""Held-out evaluation of the ghost defense against simple baselines, for the paper.

Every play is evaluated by the fold model that never trained on it (the same plays `ghost score` uses).
ADE (yards) = mean distance between predicted and real defender positions over predicted frames,
averaged per play and then over plays, as in `model.sample_ade`.

  ghost        K prior samples: mean ADE over samples, and best of K
  static       every defender stays at his last observed (snap) position
  const. vel.  every defender keeps his snap velocity
  run dirs     each extra RUN_DIR (e.g. the deterministic network) is evaluated like the ghost

Also the coverage call from p(c | snap): accuracy, macro-F1 over the classes present, per-class F1,
and the always-Cover-3 baseline. Needs a `ghost` with ModelConfig.deterministic (feature/deterministic-baseline).
Usage (from big_data_bowl/): python heldout_eval.py OUT_DIR RUN_DIR [RUN_DIR ...]   (first run: static/CV too)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ghost.model import future_mask
from ghost.preprocess import DEF, FPS
from ghost.score import fold_batches, held_out_plays, load_cross_fit
from ghost.train import load_model

K = (6, 16)
out_dir = Path(sys.argv[1])
runs = [Path(r) for r in sys.argv[2:]]
out_dir.mkdir(parents=True, exist_ok=True)


def play_ade(pred, batch, obs):
    """pred [B, ..., T, 11, 2] -> [B, ...] per-play ADE over predicted frames."""
    target = batch['dyn'][:, :, DEF, :2]
    mask = future_mask(batch['time_mask'], obs).float()                       # [B, T]
    while target.dim() < pred.dim():
        target, mask = target[:, None], mask[:, None]
    dist = (pred - target).norm(dim=-1)                                       # [B, ..., T, 11]
    return (dist * mask[..., None]).sum((-1, -2)) / (mask.sum(-1) * dist.shape[-1])


def baselines(batch, obs):
    anchor = batch['dyn'][:, obs - 1, DEF]                                    # [B, 11, F]
    T = batch['dyn'].shape[1]
    steps = (torch.arange(T, device=anchor.device) - (obs - 1)).float() / FPS  # seconds after the snap frame
    static = anchor[:, None, :, :2].expand(-1, T, -1, -1)
    cv = anchor[:, None, :, :2] + steps[None, :, None, None] * anchor[:, None, :, 2:4]
    return static, cv


rows, calls = [], []
for i, run in enumerate(runs):
    ckpts, data, dev = load_cross_fit(None, run, 'auto')
    vocab = data.meta['coverage_vocab']
    for ckpt_path in ckpts:
        model, ckpt = load_model(ckpt_path, dev)
        obs = model.cfg.obs_frames
        for idx, batch, seed in fold_batches(ckpt, data, held_out_plays(ckpt, data), int(os.environ.get("BATCH", 64)), dev):
            gen = torch.Generator(dev).manual_seed(seed)
            with torch.no_grad():
                samples = model.sample(batch, max(K), generator=gen)              # [B, K, T, 11, 2]
                ade = play_ade(samples, batch, obs)                              # [B, K]
                logits = model.encode(batch)[2]
            rec = {'run': run.name, 'fold': ckpt['fold'], 'play': idx}
            for k in K:
                rec[f'ade_mean_k{k}'] = ade[:, :k].mean(1).cpu().numpy()
                rec[f'ade_min_k{k}'] = ade[:, :k].min(1).values.cpu().numpy()
            if i == 0:
                static, cv = baselines(batch, obs)
                rec['static'] = play_ade(static, batch, obs).cpu().numpy()
                rec['const_vel'] = play_ade(cv, batch, obs).cpu().numpy()
            rows.append(pd.DataFrame(rec))
            calls.append(pd.DataFrame({'run': run.name, 'fold': ckpt['fold'],
                                       'true': [vocab[c] for c in batch['coverage'].cpu().numpy()],
                                       'pred': [vocab[c] for c in logits.argmax(-1).cpu().numpy()]}))
        print(f'{run.name} fold {ckpt["fold"]} done', flush=True)
    del data
    torch.cuda.empty_cache()

ade = pd.concat(rows, ignore_index=True)
calls = pd.concat(calls, ignore_index=True)
ade.to_csv(out_dir / 'heldout_ade_plays.csv', index=False)
calls.to_csv(out_dir / 'heldout_calls.csv', index=False)

pd.set_option('display.width', 220)
cols = [c for c in ade.columns if c.startswith(('ade_', 'static', 'const'))]
print('\n== held-out ADE (yards), mean over plays; range over folds in brackets')
for run, d in ade.groupby('run', sort=False):
    by_fold = d.groupby('fold')[cols].mean()
    print(run, f'({len(d)} plays)')
    for c in cols:
        if d[c].notna().any():
            print(f'  {c:14s} {d[c].mean():.3f}  [{by_fold[c].min():.3f}-{by_fold[c].max():.3f}]')


def f1_table(d):
    out = {}
    for c in sorted(set(d.true) | set(d.pred)):
        tp = ((d.pred == c) & (d.true == c)).sum()
        prec = tp / max((d.pred == c).sum(), 1)
        rec = tp / max((d.true == c).sum(), 1)
        out[c] = {'n': int((d.true == c).sum()), 'precision': prec, 'recall': rec,
                  'f1': 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)}
    return pd.DataFrame(out).T


print('\n== coverage call from the snap frame (held-out)')
for run, d in calls.groupby('run', sort=False):
    t = f1_table(d)
    present = t[t.n > 0]
    by_fold = d.groupby('fold').apply(lambda g: (g.true == g.pred).mean())
    print(f'{run}: accuracy {(d.true == d.pred).mean():.3f} [{by_fold.min():.3f}-{by_fold.max():.3f}], '
          f'macro-F1 {present.f1.mean():.3f}; always Cover-3 accuracy {(d.true == "Cover-3").mean():.3f}, '
          f'macro-F1 {1 / len(present) * (2 * (d.true == "Cover-3").mean() / (1 + (d.true == "Cover-3").mean())):.3f}')
    print(t.round(3).to_string())
