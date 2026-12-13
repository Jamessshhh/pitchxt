"""Is the network's advantage stable across random seeds?

Repeats the cross-validated network with different seeds on IDENTICAL folds and frames. Seed 0 is the run
saved by gnn_ablation.py (data/processed/gnn_oof_gnn_full.parquet); every extra seed is saved as soon as it
finishes, so the script can be stopped and resumed, and if the final tables fail nothing needs retraining.

python scripts/gnn_seeds.py [N_EXTRA_SEEDS] [EPOCHS]      (default 3 extra seeds, 12 epochs)"""
import sys
from pathlib import Path

import pandas as pd

from pitchxt import fit_xt
from pitchxt.data import load_actions
from pitchxt.dfl import downloaded_matches
from pitchxt.gnn import cross_validate_gnn
from pitchxt.gnn_data import build_graph_data, precompute_graph_data
from pitchxt.validate import (TUNED_PARAMS, auc, bootstrap_auc, paired_bootstrap, precompute_tuned, run_validation)

PROC = Path("data/processed")

if __name__ == "__main__":             # required: data building uses worker processes
    n_extra = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    grid = fit_xt(load_actions(43, 106))
    games = [1, 2] + downloaded_matches()
    names = [str(g) for g in games]
    precompute_graph_data(games)
    precompute_tuned(games, grid, TUNED_PARAMS)
    datasets = [build_graph_data(g) for g in games]

    seed0 = PROC / "gnn_oof_gnn_full.parquet"
    if not seed0.exists():
        print("seed 0 not found, training it now", flush=True)
        cross_validate_gnn(datasets, names, k=3, epochs=epochs, seed=0).to_parquet(seed0, index=False)
    oof = {0: pd.read_parquet(seed0)}
    for s in range(1, n_extra + 1):
        path = PROC / f"gnn_oof_seed{s}.parquet"
        if not path.exists():
            print(f"\n##### seed {s}", flush=True)
            cross_validate_gnn(datasets, names, k=3, epochs=epochs, seed=s).to_parquet(path, index=False)
        oof[s] = pd.read_parquet(path)

    table, _ = run_validation(games, grid, horizon_s=10, tuned=TUNED_PARAMS)
    for s, o in oof.items():
        table = table.merge(o[["game", "frame", "team", "gnn"]].rename(columns={"gnn": f"gnn_s{s}"}),
                            on=["game", "frame", "team"], how="inner")
    cols = [f"gnn_s{s}" for s in oof]
    table["gnn_ens"] = table[cols].mean(axis=1)

    rows = []
    for col in cols + ["gnn_ens"]:
        lo, hi = bootstrap_auc(table, col)
        d, dlo, dhi, _ = paired_bootstrap(table, col, "share_tuned", n_boot=300)
        rows.append(dict(run=col.replace("gnn_", ""), auc=auc(table[col], table["label"]), ci_low=lo, ci_high=hi,
                         vs_lookahead=d, vs_lo=dlo, vs_hi=dhi))
    res = pd.DataFrame(rows)
    print(f"\n=== shot within 10 s, {len(table)} frames, {int(table.label.sum())} positive; "
          f"look-ahead model: {auc(table['share_tuned'], table['label']):.4f} ===")
    print(res.round(4).to_string(index=False))
    per_seed = res[res["run"].str.startswith("s")]["auc"]
    print(f"\nacross {len(per_seed)} seeds: mean {per_seed.mean():.4f}, sd {per_seed.std():.4f}, "
          f"min {per_seed.min():.4f}, max {per_seed.max():.4f}")