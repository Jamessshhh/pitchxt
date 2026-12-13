"""Where does the graph network's advantage come from? Cross-validated variants with parts of the input removed.
Same folds, same frames, same epochs as gnn_cv.py; 10 s horizon only.

python scripts/gnn_ablation.py [EPOCHS]      (default 12)"""
import sys

import pandas as pd

from pitchxt import fit_xt
from pitchxt.data import load_actions
from pitchxt.dfl import downloaded_matches
from pitchxt.gnn import cross_validate_gnn
from pitchxt.gnn_data import build_graph_data, precompute_graph_data
from pitchxt.validate import (
    TUNED_PARAMS,
    auc,
    bootstrap_auc,
    paired_bootstrap,
    precompute_tuned,
    run_validation,
)

VARIANTS = {
    "gnn_full": ("graph network, full input", ()),
    "gnn_noball": ("graph network, no ball velocity", ("ball_velocity",)),
    "gnn_novel": ("graph network, no velocities at all", ("ball_velocity", "player_velocity")),
}

if __name__ == "__main__":             # required: data building uses worker processes
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    grid = fit_xt(load_actions(43, 106))
    games = [1, 2] + downloaded_matches()
    print(f"{len(games)} matches, {epochs} epochs per fold, {len(VARIANTS)} variants")

    precompute_graph_data(games)
    precompute_tuned(games, grid, TUNED_PARAMS)
    datasets = [build_graph_data(g) for g in games]

    table, _ = run_validation(games, grid, horizon_s=10, tuned=TUNED_PARAMS)
    for col, (label, drop) in VARIANTS.items():
        print(f"\n##### {label}", flush=True)
        oof = cross_validate_gnn(datasets, [str(g) for g in games], k=3, epochs=epochs, drop=drop)
        oof.to_parquet(f"data/processed/gnn_oof_{col}.parquet", index=False)
        table = table.merge(oof[["game", "frame", "team", "gnn"]].rename(columns={"gnn": col}),
                            on=["game", "frame", "team"], how="inner")

    names = {"ball_xt": "xT at ball", "depth": "team depth", "share": "Spearman, published",
             "share_tuned": "Spearman + 5 s look-ahead", **{c: v[0] for c, v in VARIANTS.items()}}
    rows = []
    for col, name in names.items():
        lo, hi = bootstrap_auc(table, col)
        rows.append((name, auc(table[col], table["label"]), lo, hi))
    print(f"\n=== shot within 10 s: {len(table)} frames, {int(table.label.sum())} positive ===")
    print(pd.DataFrame(rows, columns=["score", "auc", "ci_low", "ci_high"]).round(3).to_string(index=False))

    pairs = [("gnn_full", "gnn_noball"), ("gnn_full", "gnn_novel"), ("gnn_noball", "share_tuned"),
             ("gnn_novel", "share_tuned"), ("gnn_novel", "share"), ("gnn_novel", "depth")]
    out = []
    for a, b in pairs:
        d, lo, hi, _ = paired_bootstrap(table, a, b, n_boot=500)
        out.append({"comparison": f"{names[a]}  vs  {names[b]}", "auc_diff": d, "ci_low": lo, "ci_high": hi})
    print("\npaired differences (10 s):")
    print(pd.DataFrame(out).round(3).to_string(index=False))