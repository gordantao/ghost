"""Static example-play figure for the paper: real defense vs ghost samples, and one receiver's density.

Picks a held-out route play of PLAYER (default Davante Adams) with high H_dens8 and a typical length,
unless --game/--play are given. Uses the fold model that held the play out, as `ghost score` does.
Two steps, because the cluster env has no matplotlib:
  compute (Longleaf, from big_data_bowl/):
    python example_play.py compute RUN_DIR SCORES_CSV OUT.npz [--player NAME] [--game G --play P] [--k 6]
  plot (laptop):
    python example_play.py plot OUT.npz FIG.pdf
"""
import argparse
from pathlib import Path

import sys

import numpy as np

# Palette from ghost.animate (validated categorical slots); repeated so the plot step needs no torch.
SURFACE, INK, INK_2, RULE = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
OFFENSE, DEFENSE, GHOST = '#2a78d6', '#eb6834', '#1baf7a'
FPS = 10.0


def density(rec, defenders, sigma):
    """rec [T, 2], defenders [T, D, 2] -> [T]: sum over defenders of exp(-d^2 / 2 sigma^2)."""
    d2 = ((defenders - rec[:, None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2)).sum(-1)


def compute(argv):
    import pandas as pd
    from ghost.animate import ghost_play, holdout_checkpoint
    from ghost.preprocess import GROUP_VOCAB, OFF
    from ghost.score import load_cross_fit, player_names
    from ghost.train import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('scores', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--player', default='Davante Adams')
    ap.add_argument('--game', type=int)
    ap.add_argument('--play', type=int)
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    ckpts, data, dev = load_cross_fit(None, args.run, 'cpu')
    names = player_names([Path('data/raw/bdb2023/players.csv'), Path('data/raw/bdb2025/players.csv')])
    nfl = names[names == args.player].index[0]
    p = pd.read_csv(args.scores)
    p = p[(p.nfl_id == nfl) & p.ran_route]
    if args.game is None:
        typical = p[p.n_frames.between(22, 32)]
        row = typical.sort_values('H_dens8_centered', ascending=False).iloc[0]
    else:
        row = p[(p.game_id == args.game) & (p.play_id == args.play)].iloc[0]
    idx = int(np.flatnonzero((data.game_id == row.game_id) & (data.play_id == row.play_id))[0])
    model, ckpt = load_model(holdout_checkpoint(ckpts, data.game_id, idx), dev)
    play = ghost_play(model, data, idx, args.k, actual_call=False, seed=args.seed)
    T = int(data.length[idx])
    dyn, ghost, group = play['dyn'][:T], play['ghost'][:, :T], play['group']
    slot = int(np.flatnonzero(data.nfl_id[idx][OFF] == nfl)[0])
    print(f'game {row.game_id} play {row.play_id}: {T} frames, H_dens8 {row.H_dens8:+.3f} '
          f'(centered {row.H_dens8_centered:+.3f}), H_dens1 {row.H_dens1:+.3f}, fold {ckpt["fold"]}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, dyn=dyn, ghost=ghost, slot=slot, k=args.k, player=args.player,
             skip=np.array([GROUP_VOCAB[g] in ('OL', 'QB') for g in group[:11]]),
             info=f'game {row.game_id} play {row.play_id}')


def plot(npz, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    z = np.load(npz)
    dyn, ghost, slot, k, player, skip = z['dyn'], z['ghost'], int(z['slot']), int(z['k']), str(z['player']), z['skip']
    T = dyn.shape[0]
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': RULE, 'axes.labelcolor': INK,
                         'xtick.color': INK_2, 'ytick.color': INK_2})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={'width_ratios': [1.6, 1.0]})

    # (a) paths: x downfield (line of scrimmage at 0), y across the field
    ax.axvline(0, color=RULE, lw=1, zorder=0)
    for j in range(11):
        if skip[j]:
            continue
        me = j == slot
        ax.plot(dyn[:, j, 0], dyn[:, j, 1], color=OFFENSE, lw=2.2 if me else 1.0, alpha=1 if me else 0.55, zorder=3)
        ax.scatter(*dyn[-1, j], s=18 if me else 8, color=OFFENSE, zorder=4)
    ax.annotate(player, dyn[-1, slot], xytext=(4, 4), textcoords='offset points', fontsize=7, color=INK)
    for s in range(k):
        for j in range(11):
            ax.plot(ghost[s, :, j, 0], ghost[s, :, j, 1], color=GHOST, lw=0.6, alpha=0.45, zorder=1)
    for j in range(11):
        d = dyn[:, 11 + j]
        ax.plot(d[:, 0], d[:, 1], color=DEFENSE, lw=1.2, zorder=2)
        ax.scatter(*d[-1], s=10, marker='s', color=DEFENSE, zorder=2)
    ax.set_aspect('equal')
    ax.set_xlabel('yards past the line of scrimmage')
    ax.set_ylabel('yards from the field center')
    ax.set_title('(a) Snap to throw', loc='left', fontsize=8, color=INK)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    # (b) the receiver's defender density over time, real vs each ghost sample, at both bandwidths
    t = np.arange(T) / FPS
    rec = dyn[:, slot]
    for sigma, style in ((8, '-'), (1, '--')):
        real = density(rec, dyn[:, 11:22], sigma)
        ghosts = np.stack([density(rec, ghost[s], sigma) for s in range(k)])
        bx.fill_between(t, ghosts.min(0), ghosts.max(0), color=GHOST, alpha=0.18, lw=0)
        bx.plot(t, ghosts.mean(0), color=GHOST, ls=style, lw=1.2)
        bx.plot(t, real, color=DEFENSE, ls=style, lw=1.4)
        bx.annotate(rf'$\sigma = {sigma}$', (t[-1], real[-1]), xytext=(3, 0), textcoords='offset points',
                    fontsize=7, color=INK_2, va='center')
    bx.set_xlabel('seconds after the snap')
    bx.set_ylabel(f'defender density around {player.split()[-1]}')
    bx.set_title('(b) Real vs. ghost density', loc='left', fontsize=8, color=INK)
    bx.grid(axis='y', color=RULE, lw=0.6)
    for side in ('top', 'right'):
        bx.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], color=OFFENSE, lw=1.5, label='offense'),
               plt.Line2D([], [], color=DEFENSE, lw=1.5, label='real defense'),
               plt.Line2D([], [], color=GHOST, lw=1.0, label=f'ghost defense ({k} samples; in (b) mean and range)'),
               plt.Line2D([], [], color=INK_2, lw=1.0, label=r'(b) solid $\sigma = 8$, dashed $\sigma = 1$'),
               ]
    handles[-1].set_linestyle('-')
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix('.png'), dpi=200)


if __name__ == '__main__':
    if sys.argv[1] == 'compute':
        compute(sys.argv[2:])
    else:
        plot(Path(sys.argv[2]), Path(sys.argv[3]))
