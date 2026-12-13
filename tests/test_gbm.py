import numpy as np
import pandas as pd
import pytest

from pitchxt.features import GOAL_X, feature_columns, geometry_features
from pitchxt.folds import match_folds


def test_match_folds_partition_the_matches_and_are_reproducible():
    folds = match_folds(9, k=3, seed=0)
    assert sorted(i for f in folds for i in f) == list(range(9)) and all(len(f) == 3 for f in folds)
    order = np.random.default_rng(0).permutation(9)
    assert folds == [sorted(order[i::3].tolist()) for i in range(3)]          # the assignment used for the tuning
    assert match_folds(9, 3, 0) == folds and match_folds(9, 3, 1) != folds
    assert len(match_folds(2, k=3)) == 2                                       # never more folds than matches


def _frames(n=5):
    P = 12
    players = np.zeros((n, 2, P, 4), dtype=np.float32)
    mask = np.zeros((n, 2, P), dtype=bool)
    mask[:, :, :3] = True
    players[:, 0, :3, 0] = [10.0, 20.0, 30.0]            # home x in the home frame
    players[:, 0, :3, 2] = 2.0                            # home forward speed
    players[:, 1, :3, 0] = [-10.0, -20.0, -30.0]         # away x; away attacks toward -x, so these are advanced
    players[:, 1, :3, 2] = -3.0                           # away forward speed 3 m/s
    ball = np.tile(np.array([[25.0, 4.0, 5.0, -1.0]], dtype=np.float32), (n, 1))
    return {"players": players, "mask": mask, "ball": ball, "frames": np.arange(n) * 25, "n_detected": np.full(n, 22),
                "y_home_5": np.zeros(n, bool), "y_home_10": np.ones(n, bool), "y_home_15": np.ones(n, bool),
                "y_away_5": np.zeros(n, bool), "y_away_10": np.zeros(n, bool), "y_away_15": np.zeros(n, bool)}


def test_geometry_features_are_in_each_teams_own_attacking_direction():
    f = geometry_features(_frames())
    n = 5
    home, away = f.iloc[:n], f.iloc[n:]
    assert list(f["team"].unique()) == ["home", "away"] and len(f) == 2 * n
    assert home["own_mean_x"].iloc[0] == 20.0 and away["own_mean_x"].iloc[0] == 20.0     # away view: -(-20) = 20
    assert home["own_mean_vx"].iloc[0] == 2.0 and away["own_mean_vx"].iloc[0] == 3.0     # both toward goal
    assert home["ball_x"].iloc[0] == 25.0 and away["ball_x"].iloc[0] == -25.0             # same ball, other direction
    assert np.isclose(home["ball_goal_dist"].iloc[0], np.hypot(GOAL_X - 25.0, 4.0))
    assert home["own_n"].iloc[0] == 3 and home["opp_n"].iloc[0] == 3
    assert home["own_ahead"].iloc[0] == 1 and home["opp_ahead"].iloc[0] == 0             # only the player at x=30 is ahead of the ball
    assert np.isclose(home["own_d1"].iloc[0], np.hypot(5.0, 4.0)) and home["own_n_10"].iloc[0] == 2
    assert home["depth_diff"].iloc[0] == 0.0                                              # own mean 20, opponent's mean -20
    assert home["opp_line_x"].iloc[0] == -20.0 and home["ball_to_opp_line"].iloc[0] == -45.0
    assert f["y10"].iloc[:n].all() and not f["y10"].iloc[n:].any()                          # labels follow the right team
    assert "y10" not in feature_columns(f) and "ball_x" in feature_columns(f)


def test_geometry_features_ignore_absent_players():
    d = _frames()
    d["mask"][:, 0, 2] = False                           # the third home player is absent
    f = geometry_features(d)
    assert f["own_n"].iloc[0] == 2 and f["own_mean_x"].iloc[0] == 15.0
    d["mask"][:, :, :] = False                            # nobody tracked at all: no crash, NaN features
    assert geometry_features(d)["own_mean_x"].isna().all()


def test_gradient_boosting_learns_and_respects_the_folds():
    pytest.importorskip("sklearn")
    from pitchxt.gbm import cross_validate_gbm, fit_predict
    from pitchxt.validate import auc

    rng = np.random.default_rng(3)
    n = 3000
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (x["a"] + 0.3 * rng.normal(size=n)) > 1.0
    p = fit_predict(x[:2000], y[:2000], x[2000:])
    assert auc(p, y[2000:]) > 0.9

    table = x.assign(label=y, game=np.where(np.arange(n) < 1000, "A", np.where(np.arange(n) < 2000, "B", "C")))
    pred = cross_validate_gbm(table, ["a", "b"], "label", folds=[[0], [1], [2]], game_order=["A", "B", "C"])
    assert pred.notna().all() and auc(pred, y) > 0.9