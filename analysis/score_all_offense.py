"""Run `ghost score` but keep every offensive player, not just WR/TE/RB (diagnostic for ghost bias)."""
import sys
from pathlib import Path
import ghost.score as s
from ghost.preprocess import GROUP_VOCAB

s.RECEIVER_IDS = [GROUP_VOCAB.index(g) for g in GROUP_VOCAB if g != "BALL"]
run = Path(sys.argv[1])
s.score(None, run, run / "scores_all_offense")
