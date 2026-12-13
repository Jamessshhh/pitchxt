"""Metrics beyond AUC, calibration, and a field-position check for the cross-validated models (10 s horizon).

Needs the out-of-fold predictions written by gnn_ablation.py (network) and gbm_baseline.py (trees).

python scripts/extra_metrics.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pitchxt import fit_xt
from pitchxt.data import load_actions
from pitchxt.dfl import downloaded_matches
from pitchxt.features import geometry_features
from pitchxt.gnn_data import build_graph_data, precompute_graph_data
from pitchxt.metrics import (
    average_precision,
    brier,
    brier_skill,
    calibration_table,
    metric_summary,
    paired_stat_diff,
    stratified_auc,
)
from pitchxt.validate import (
    TUNED_PARAMS,
    paired_bootstrap,
    precompute_tuned,
    run_validation,
)

PROC = Path("data/processed")
SCORES = {"ball_xt": "xT at ball", "depth": "team depth", "share": "Spearman, published",
          "share_tuned": "Spearman + 5 s look-ahead", "gbm_geo": "trees on geometry",
          "gbm_geo_hand": "trees on geometry + hand-built", "gnn": "graph network"}
PROBABILITIES = ["gnn", "gbm_geo", "gbm_geo_hand"]

if __name__ == "__main__":
    grid = fit_xt(load_actions(43, 106))
    games = [1, 2] + downloaded_matches()
    precompute_graph_data(games)
    precompute_tuned(games, grid, TUNED_PARAMS)

    table, _ = run_validation(games, grid, horizon_s=10, tuned=TUNED_PARAMS)
    feats = pd.concat([geometry_features(build_graph_data(g)).assign(game=str(g))[["game", "frame", "team", "ball_x"]]
                       for g in games], ignore_index=True)
    table = table.merge(feats, on=["game", "frame", "team"], how="inner")
    for f in (PROC / "gnn_oof_gnn_full.parquet", PROC / "gbm_oof_gbm_geo.parquet", PROC / "gbm_oof_gbm_geo_hand.parquet"):
        table = table.merge(pd.read_parquet(f), on=["game", "frame", "team"], how="inner")
    print(f"{len(table)} frames, {int(table.label.sum())} positive (base rate {table.label.mean():.1%})")

    print("\n=== ranking metrics (shot within 10 s) ===")
    summary = metric_summary(table, SCORES)
    print(summary.round(3).to_string(index=False))
    print("\nchance level for average precision = the base rate; lift@2% = precision in the top 2% / base rate")

    print("\n=== probability quality (the three models that output probabilities) ===")
    prob = pd.DataFrame([{"score": SCORES[c], "brier": brier(table[c], table.label), "brier_skill": brier_skill(table[c], table.label),
                          "mean_prediction": table[c].mean()} for c in PROBABILITIES])
    print(prob.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    top = 0.0
    for c, colour in zip(PROBABILITIES, ("#2a9d8f", "#d9a441", "#7b2d8e")):
        cal = calibration_table(table[c], table.label)
        top = max(top, cal["mean_predicted"].max(), cal["observed"].max())
        ax.plot(cal["mean_predicted"], cal["observed"], "o-", color=colour, label=SCORES[c])
    ax.plot([0, top], [0, top], "--", color="#999", label="perfectly calibrated")
    ax.set_xlabel("predicted probability of a shot within 10 s")
    ax.set_ylabel("observed rate")
    ax.set_title("Calibration (out-of-fold, equal-count bins)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("docs/calibration.png", dpi=130, bbox_inches="tight")
    print("saved docs/calibration.png")

    print("\n=== is it just field position? AUC by where the ball is (in the viewing team's attacking direction) ===")
    strata = stratified_auc(table, SCORES, "ball_x", [-60, -17.5, 17.5, 60],
                            ["defensive third (x < -17.5)", "middle third", "attacking third (x > 17.5)"])
    print(strata.round(3).to_string(index=False))
    att = table[table["ball_x"] >= 17.5]
    for a, b in (("gnn", "gbm_geo"), ("gbm_geo", "share_tuned"), ("gnn", "share_tuned"), ("gbm_geo", "ball_xt"),
                 ("share_tuned", "ball_xt")):
        d, lo, hi, _ = paired_bootstrap(att, a, b, n_boot=300)
        dp, plo, phi = paired_stat_diff(att, a, b, average_precision, n_boot=200)
        print(f"attacking third only, {SCORES[a]} minus {SCORES[b]}: AUC {d:+.3f} ({lo:+.3f} to {hi:+.3f}), "
              f"AP {dp:+.3f} ({plo:+.3f} to {phi:+.3f})")