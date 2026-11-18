import numpy as np
import pytest

from ghost.data import game_folds, split_indices


def test_folds_keep_games_together():
    game_id = np.repeat(np.arange(20), 7)
    folds = game_folds(game_id, n_folds=5, seed=0)
    for g in np.unique(game_id):
        assert len(set(folds[game_id == g])) == 1
    assert set(folds) == set(range(5))


def test_split_is_disjoint_by_game():
    game_id = np.repeat(np.arange(30), 5)
    train, val, held = split_indices(game_id, fold=2, n_folds=5, val_frac=0.1, seed=0)
    assert len(train) + len(val) + len(held) == len(game_id)
    games = [set(game_id[i]) for i in (train, val, held)]
    assert not (games[0] & games[1] or games[0] & games[2] or games[1] & games[2])

    train, val, held = split_indices(game_id, fold=None, n_folds=5, val_frac=0.1, seed=0)
    assert len(held) == 0 and len(train) + len(val) == len(game_id)


def test_season_holdout_holds_out_exactly_that_season():
    game_id = np.repeat(np.arange(40), 5)
    season = np.where(game_id < 25, 2021, 2022)
    for year in (2021, 2022):
        train, val, held = split_indices(game_id, fold=3, n_folds=5, val_frac=0.1, seed=0,
                                         season=season, holdout_season=year)
        assert set(held) == set(np.flatnonzero(season == year))
        assert (season[train] != year).all() and (season[val] != year).all()
        assert len(train) + len(val) + len(held) == len(game_id)
        assert not set(game_id[train]) & set(game_id[val])


def test_season_holdout_needs_a_known_season():
    game_id = np.repeat(np.arange(10), 3)
    with pytest.raises(ValueError, match='stores season'):
        split_indices(game_id, None, 5, 0.1, 0, season=None, holdout_season=2021)
    with pytest.raises(ValueError, match='no plays from season 2023'):
        split_indices(game_id, None, 5, 0.1, 0, season=np.full(30, 2021), holdout_season=2023)
