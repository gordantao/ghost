# Paper analyses

Scripts behind the numbers, tables and figures in the HALO paper. They sit on top of the `ghost` package: the GPU
ones load fold models, and the rest read the CSVs that `ghost score` writes. Run them from the repo root
(`python analysis-scripts/<script>.py ...`). Every script's docstring gives its usage. Most CSV-only scripts are safe on the
laptop. The GPU ones, and those that need Longleaf-only intermediate files, ran on Longleaf; their `.sbatch` files are
here too. Paths inside the job scripts point at the author's Longleaf work directory, so change them before reuse.

## Runs

| Run dir | What it is |
|---|---|
| `runs/bdb2023_2025_e160_causal_L0` | main model: 5 cross-fit folds, 160 epochs, cosine LR, `--lookahead 0` |
| `runs/bdb2023_2025_e160_cosine` | same, no causal masks (robustness check, "Alt. rank" in the leaderboards) |
| `runs/season_holdout_e160_cosine` | one model per held-out season (`--holdout-season`), no causal masks |
| `runs/bdb2023_2025_h20_e160_cosine` | trained and scored on plays cut to 20 frames (`make_horizon_cache.py`) |

`scores_v5` in each run is `ghost score` output (route-run plays, centered by fold, position group, alignment and
frame offset, density at sigma = 1 and 8).

## Paper section to script

| Paper result | Script |
|---|---|
| Held-out ADE table (vs baselines), coverage-call accuracy and macro-F1, season-holdout ADE | `heldout_eval.py`, `season_holdout_summary.py` (`heldout_job.sbatch`, `eval_job.sbatch`) |
| Example-play figure | `example_play.py` |
| Nearest-distance and density calibration, game-state response, call mix by situation | `review_gpu.py` (`review_gpu.sbatch`); `ghost calibration` for all receivers |
| Calibration of the scores (offsets by play length, fold, alignment) | `results_final.py`, `snap_alignment.py`, `fold_season_diagnostics.py` |
| Reliability table (split-half, stability, residual separation, team-adjusted ranking) | `results_final_reliability.py`, `results_final.py`, `results_prelim.py` (shared helpers) |
| Disattenuated correlations, team R2 with permutation null, team share across disjoint halves, player-season reliability, 2022 outcome check | `review_analyses.py` |
| Adjusted reliabilities (lateral distance, route shape, offense and defense team-season, leave-one-out offense) | `route_shape.py`, `team_adjust.py` |
| Bandwidth grid and the season-split choice | `tune_sigma.py`, `density_compare.py` |
| Reliability of reference stats (targets, yards, separation) | `reference_reliability.py`, `paper_reliability.py` |
| Fixed 2.0 s horizon and season holdout on centered scores | `make_horizon_cache.py`, `score_first_frames.py`, `robustness_centered.py`; `submit_review_experiments.sh` trains the runs |
| Leaderboard tables and figure | `leaderboards.py` |

Earlier drafts used `results_pending.py` (raw-H versions of the holdout and horizon checks), `results_centered.py`,
and `score_all_offense.py` (+ `.sbatch`). They're kept for the record. `branch_job.sbatch` ran code from feature
branches before they were merged into `main`.
