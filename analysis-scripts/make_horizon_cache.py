"""Fixed-horizon cache for the play-length leakage check (methodology review #80, #110).

Keeps only plays that last at least `--frames` frames and cuts every one of them
at that many frames, so every play has the same length and the time mask no
longer tells the ghost when the ball is thrown. Train and score on it with the
normal CLI (`ghost train --data <out> ...`).

Usage: python make_horizon_cache.py data/processed/bdb2023_2025.npz data/processed/bdb2023_2025_h20.npz --frames 20
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('src', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--frames', type=int, default=20)
    args = ap.parse_args()

    arrays = np.load(args.src)
    meta = json.loads(args.src.with_suffix('.json').read_text())
    keep = arrays['length'] >= args.frames
    out = {}
    for key in arrays.files:
        a = arrays[key][keep]
        if key == 'dyn':
            a = np.ascontiguousarray(a[:, :args.frames])
        elif key == 'length':
            a = np.full_like(a, args.frames)
        out[key] = a
    np.savez(args.out, **out)
    meta.update(max_frames=args.frames, n_plays=int(keep.sum()), horizon_frames=args.frames,
                derived_from=str(args.src), dropped_shorter=int((~keep).sum()))
    args.out.with_suffix('.json').write_text(json.dumps(meta, indent=1))
    print(f'kept {keep.sum()} of {len(keep)} plays, cut to {args.frames} frames -> {args.out}')


if __name__ == '__main__':
    main()
