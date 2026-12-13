"""Gradient-boosted trees on engineered features: is the neural network actually needed?

Two baselines, trained on the same match-level folds as the network and scored on the same frames:
  geometry         ~45 features of where the ball and players are (no pitch control)
  geometry + hand  the same plus the hand-built scores (threat share, team depth, xT at the ball)
Settings are fixed in advance (see pitchxt/gbm.py); nothing is tuned on a test fold.

python scripts/gbm_baseline.py"""
from pathlib import Path

import pandas as pd

from pitchxt import fit_xt
from pitchxt.data import load_actions
from pitchxt.dfl import downloaded_matches
from pitchxt.features import feature_columns, geometry_features
from pitchxt.folds import match_folds
from pitchxt.gbm import cross_validate_gbm
from pitchxt.gnn_data import build_graph_data, precompute_graph_data
from pitchxt.validate import (
    TUNED_PARAMS,
    auc,
    bootstrap_auc,
    paired_bootstrap,
    precompute_tuned,
    run_validation,
)

PROC = Path("data/processed")
HAND = ["share", "share_tuned", "share_voronoi", "ball_xt", "depth"]

if __name__ == "__main__":
    grid = fit_xt(load_actions(43, 106))
    games = [1, 2] + downloaded_matches()
    names = [str(g) for g in games]
    precompute_graph_data(games)
    precompute_tuned(games, grid, TUNED_PARAMS)

    feats = pd.concat([geometry_features(build_graph_data(g)).assign(game=str(g)) for g in games], ignore_index=True)
    base, _ = run_validation(games, grid, horizon_s=10, tuned=TUNED_PARAMS)
    data = base.merge(feats, on=["game", "frame", "team"], how="inner")
    print(f"{len(data)} frames; label agrees with the validation table: {bool((data['label'] == data['y10']).all())}")

    folds = match_folds(len(games), 3, 0)
    geo = feature_columns(feats)
    print(f"{len(geo)} geometry features; training {len(folds)} folds x 2 models...")
    data["gbm_geo"] = cross_validate_gbm(data, geo, "y10", folds, names)
    data["gbm_geo_hand"] = cross_validate_gbm(data, geo + HAND, "y10", folds, names)
    for col in ("gbm_geo", "gbm_geo_hand"):
        data[["game", "frame", "team", col]].to_parquet(PROC / f"gbm_oof_{col}.parquet", index=False)

    gnn = pd.read_parquet(PROC / "gnn_oof_gnn_full.parquet")[["game", "frame", "team", "gnn"]]
    display = {"depth": "team depth", "share": "Spearman, published", "share_tuned": "Spearman + 5 s look-ahead",
               "gbm_geo": "trees on geometry", "gbm_geo_hand": "trees on geometry + hand-built", "gnn": "graph network"}
    for h in (5, 10, 15):
        table, _ = run_validation(games, grid, horizon_s=h, tuned=TUNED_PARAMS)
        table = table.merge(data[["game", "frame", "team", "gbm_geo", "gbm_geo_hand"]], on=["game", "frame", "team"], how="inner")
        table = table.merge(gnn, on=["game", "frame", "team"], how="inner")
        rows = []
        for col, name in display.items():
            lo, hi = bootstrap_auc(table, col)
            rows.append((name, auc(table[col], table["label"]), lo, hi))
        print(f"\n=== shot within {h} s: {len(table)} frames, {int(table.label.sum())} positive ===")
        print(pd.DataFrame(rows, columns=["score", "auc", "ci_low", "ci_high"]).round(3).to_string(index=False))
        if h == 10:
            out = []
            for a, b in (("gnn", "gbm_geo"), ("gnn", "gbm_geo_hand"), ("gbm_geo", "share_tuned"), ("gbm_geo_hand", "share_tuned")):
                d, lo, hi, _ = paired_bootstrap(table, a, b, n_boot=300)
                out.append({"comparison": f"{display[a]}  vs  {display[b]}", "auc_diff": d, "ci_low": lo, "ci_high": hi})
            print("\npaired differences (10 s):")
            print(pd.DataFrame(out).round(3).to_string(index=False))