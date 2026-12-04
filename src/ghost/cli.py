"""Command line entry point: `ghost preprocess | train | score | sample-size | calibration | animate`."""
from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

from .model import ModelConfig
from .train import TrainConfig

DEFAULT_RAW = Path('data/raw/bdb2023')
DEFAULT_DATA = Path('data/processed/bdb2023.npz')
DEFAULT_RUNS = Path('runs/default')
DEFAULT_PLAYERS = [Path('data/raw/bdb2023/players.csv'), Path('data/raw/bdb2025/players.csv')]


def add_dataclass_args(parser: argparse.ArgumentParser, cls, skip=()) -> None:
    for f in fields(cls):
        if f.name in skip:
            continue
        kind = type(f.default)
        if kind is bool:  # type=bool would read '--flag false' as True
            kind = lambda v: {'true': True, '1': True, 'false': False, '0': False}[v.lower()]  # noqa: E731
        parser.add_argument(f'--{f.name.replace("_", "-")}', type=kind, default=None,
                            help=f'default: {f.default}')


def collect(args: argparse.Namespace, cls, skip=()) -> dict:
    return {f.name: getattr(args, f.name) for f in fields(cls)
            if f.name not in skip and getattr(args, f.name) is not None}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='ghost')
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('preprocess', help='raw tracking CSVs -> array cache')
    p.add_argument('--raw', type=Path, action='append', default=None,
                   help=f'raw BDB directory; repeat to combine releases (default: {DEFAULT_RAW})')
    p.add_argument('--out', type=Path, default=DEFAULT_DATA)
    p.add_argument('--max-frames', type=int, default=70,
                   help='longest snap-to-throw window kept; plays that throw later are dropped')
    p.add_argument('--min-frames', type=int, default=10)

    model_required = ('n_dyn', 'n_glob', 'n_coverage', 'max_frames')
    p = sub.add_parser('train', help='train one fold (or all data with --fold all, or one season holdout)')
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    p.add_argument('--fold', default='0', help='held-out fold index, or "all"')
    p.add_argument('--holdout-season', type=int, default=None,
                   help='hold out every play from this season instead of a fold -> <runs>/season<YEAR>')
    p.add_argument('--n-folds', type=int, default=5)
    p.add_argument('--device', default='auto')
    add_dataclass_args(p, ModelConfig, skip=model_required)
    add_dataclass_args(p, TrainConfig)

    p = sub.add_parser('score', help='heliocentricity from cross-fitted fold (or season-holdout) models')
    p.add_argument('--data', type=Path, default=None, help='default: the cache the folds trained on')
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    p.add_argument('--out', type=Path, default=None, help='default: <runs>/scores')
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--players', type=Path, action='append', default=None,
                   help='players.csv for names; repeatable (default: every release in data/raw)')
    p.add_argument('--include-blockers', action='store_true',
                   help='also aggregate plays where the receiver stayed in to block (default: route runners only)')
    p.add_argument('--min-plays', type=int, default=None,
                   help='leave players with fewer aggregated plays out of player_scores.csv '
                        '(default: the lower quartile of players by play count)')
    p.add_argument('--density-sigmas', type=float, nargs='+', default=[1, 8],
                   help='defender-density bandwidths in yards; one H_dens{sigma} column each '
                        '(player_scores.csv is sorted by H_dens8 when 8 is among them)')
    p.add_argument('--device', default='auto')

    p = sub.add_parser('sample-size', help='how many ghost samples score needs (per-play Monte Carlo error)')
    p.add_argument('--data', type=Path, default=None, help='default: the cache the folds trained on')
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    p.add_argument('--out', type=Path, default=None, help='default: <runs>/sample_size')
    p.add_argument('--samples', type=int, default=128, help='ghost samples per play for estimating their spread')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--eps', type=float, default=0.05,
                   help='largest share of the real spread of H that Monte Carlo noise may be')
    p.add_argument('--quantile', type=float, default=0.9,
                   help='share of play-receivers whose standard error must be within the tolerance')
    p.add_argument('--delta', type=float, default=None,
                   help='tolerance on the standard error in yards (default: sqrt(eps * V))')
    p.add_argument('--plays-per-fold', type=int, default=None, help='random subset of each fold (default: all)')
    p.add_argument('--current-k', type=int, default=16, help='K to compare against (score --samples)')
    p.add_argument('--include-blockers', action='store_true',
                   help='also count plays where the receiver stayed in to block (default: route runners only)')
    p.add_argument('--device', default='auto')

    p = sub.add_parser('calibration', help='PIT calibration of the ghost nearest-defender distance')
    p.add_argument('--data', type=Path, default=None, help='default: the cache the folds trained on')
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    p.add_argument('--out', type=Path, default=None, help='default: <runs>/calibration')
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--plays-per-fold', type=int, default=None, help='random subset of each fold (default: all)')
    p.add_argument('--device', default='auto')

    p = sub.add_parser('animate', help='animate one play with its ghost defense (random by default)')
    p.add_argument('--runs', type=Path, default=DEFAULT_RUNS)
    p.add_argument('--play-id', type=int, default=None, help='default: a random play')
    p.add_argument('--game-id', type=int, default=None, help='needed when the play id occurs in several games')
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--actual-call', action='store_true',
                   help="run the ghost with the defense's real coverage call (the H_within ghost)")
    p.add_argument('--out', type=Path, default=None, help='default: <runs>/animations/<game>_<play>.gif')
    p.add_argument('--show', action='store_true', help='open a window instead of saving a GIF')
    p.add_argument('--seed', type=int, default=None, help='fixes the random play and the ghost samples')
    p.add_argument('--players', type=Path, action='append', default=None,
                   help='players.csv for names; repeatable (default: every release in data/raw)')
    p.add_argument('--device', default='cpu')

    args = parser.parse_args(argv)
    if args.command == 'preprocess':
        from .preprocess import preprocess
        preprocess(args.raw or [DEFAULT_RAW], args.out, args.max_frames, args.min_frames)
    elif args.command == 'train':
        from .train import train
        if args.holdout_season is not None:
            fold, out_dir = None, args.runs / f'season{args.holdout_season}'
        else:
            fold = None if args.fold == 'all' else int(args.fold)
            out_dir = args.runs / ('all' if fold is None else f'fold{fold}')
        train(args.data, out_dir, fold, args.n_folds,
              collect(args, ModelConfig, skip=model_required),
              TrainConfig(**collect(args, TrainConfig)), args.device, args.holdout_season)
    elif args.command == 'score':
        from .score import score
        score(args.data, args.runs, args.out or args.runs / 'scores', args.samples,
              args.batch_size, args.players or DEFAULT_PLAYERS, args.device,
              include_blockers=args.include_blockers, min_plays=args.min_plays,
              density_sigmas=args.density_sigmas)
    elif args.command == 'sample-size':
        from .sample_size import sample_size
        sample_size(args.data, args.runs, args.out or args.runs / 'sample_size', args.samples, args.batch_size,
                    args.eps, args.quantile, args.delta, args.plays_per_fold, args.current_k, args.device,
                    include_blockers=args.include_blockers)
    elif args.command == 'calibration':
        from .calibration import calibration
        calibration(args.data, args.runs, args.out or args.runs / 'calibration', args.samples,
                    args.batch_size, args.plays_per_fold, args.device)
    elif args.command == 'animate':
        from .animate import animate
        animate(args.runs, args.out, args.game_id, args.play_id, args.samples, args.actual_call,
                args.players or DEFAULT_PLAYERS, args.seed, args.device, args.show)


if __name__ == '__main__':
    main()
