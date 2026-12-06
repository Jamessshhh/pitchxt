"""Hand-crafted geometry features for each frame and team view, for a gradient-boosted baseline.

Everything is computed from the same arrays the graph network sees (players, ball, masks) and is expressed
in the viewing team's attacking direction (+x), with no pitch control involved. This is the standard
"engineered features + trees" alternative to a neural network.
"""
import warnings

import numpy as np
import pandas as pd

from .gnn_data import HORIZONS

GOAL_X = 52.5
META = {"frame", "team", "n_detected", "game"} | {f"y{h}" for h in HORIZONS}


def _view(data, view):
    own, opp = (0, 1) if view == 0 else (1, 0)
    sign = np.float32(1.0 if view == 0 else -1.0)
    return data["players"][:, own] * sign, data["mask"][:, own], data["players"][:, opp] * sign, data["mask"][:, opp], data["ball"] * sign


def _ball_features(ball):
    bx, by = ball[:, 0], ball[:, 1]
    return {"ball_x": bx, "ball_abs_y": np.abs(by), "ball_vx": ball[:, 2], "ball_abs_vy": np.abs(ball[:, 3]),
            "ball_speed": np.hypot(ball[:, 2], ball[:, 3]), "ball_goal_dist": np.hypot(GOAL_X - bx, by),
            "ball_goal_angle": np.abs(np.arctan2(by, GOAL_X - bx))}


def _team_features(prefix, players, mask, ball):
    x, y = np.where(mask, players[..., 0], np.nan), np.where(mask, players[..., 1], np.nan)
    vx, vy = np.where(mask, players[..., 2], np.nan), np.where(mask, players[..., 3], np.nan)
    d = np.hypot(x - ball[:, [0]], y - ball[:, [1]])
    nearest = np.sort(d, axis=1)[:, :3]                                  # NaN sorts last
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        top4 = -np.sort(-x, axis=1)[:, :4]                               # the four largest x (deepest, for the opponent)
        out = {
            f"{prefix}_n": mask.sum(axis=1), f"{prefix}_mean_x": np.nanmean(x, axis=1), f"{prefix}_std_x": np.nanstd(x, axis=1),
            f"{prefix}_std_y": np.nanstd(y, axis=1), f"{prefix}_mean_vx": np.nanmean(vx, axis=1),
            f"{prefix}_speed": np.nanmean(np.hypot(vx, vy), axis=1), f"{prefix}_mean_d": np.nanmean(d, axis=1),
            f"{prefix}_n_10": (d < 10).sum(axis=1), f"{prefix}_n_20": (d < 20).sum(axis=1), f"{prefix}_n_30": (d < 30).sum(axis=1),
            f"{prefix}_ahead": (x > ball[:, [0]]).sum(axis=1), f"{prefix}_line_x": np.nanmean(top4, axis=1),
        }
    for j in range(3):
        out[f"{prefix}_d{j + 1}"] = nearest[:, j]
    return out


def geometry_features(data):
    """One row per frame and team view (home's view first, then away's). Returns a DataFrame with the meta
    columns (frame, team, n_detected, y5, y10, y15) and the feature columns."""
    parts = []
    for view, team in ((0, "home"), (1, "away")):
        own_p, own_m, opp_p, opp_m, ball = _view(data, view)
        f = {"frame": data["frames"], "team": team, "n_detected": data["n_detected"]}
        f.update(_ball_features(ball))
        f.update(_team_features("own", own_p, own_m, ball))
        f.update(_team_features("opp", opp_p, opp_m, ball))
        f["depth_diff"] = f["own_mean_x"] + f["opp_mean_x"]              # own depth minus opponent depth
        f["ball_to_opp_line"] = f["opp_line_x"] - ball[:, 0]
        for h in HORIZONS:
            f[f"y{h}"] = data[f"y_{team}_{h}"]
        parts.append(pd.DataFrame(f))
    return pd.concat(parts, ignore_index=True)


def feature_columns(df):
    return [c for c in df.columns if c not in META]