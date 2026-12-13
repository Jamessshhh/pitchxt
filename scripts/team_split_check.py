"""Could the same team appearing in both training and test matches inflate the network's score?

1. prints which teams played in which match, and whether the folds used so far keep teams apart;
2. if they do not, retrains the network on a split that does (same seed as the main run) and compares.

python scripts/team_split_check.py [EPOCHS]      (default 12)"""
import sys
from pathlib import Path

import pandas as pd

from pitchxt import fit_xt
from pitchxt.data import load_actions
from pitchxt.dfl import downloaded_matches
from pitchxt.folds import match_folds
from pitchxt.gnn import cross_validate_gnn
from pitchxt.gnn_data import build_graph_data, precompute_graph_data
from pitchxt.teams import fold_leakage, team_safe_folds, teams_by_game
from pitchxt.validate import (
    TUNED_PARAMS,
    auc,
    bootstrap_auc,
    paired_bootstrap,
    precompute_tuned,
    run_validation,
)

PROC = Path("data/processed")

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    grid = fit_xt(load_actions(43, 106))
    games = [1, 2] + downloaded_matches()
    names = [str(g) for g in games]

    team_names = teams_by_game(games, names=True)
    teams = {g: set(v) for g, v in team_names.items()}
    print("teams per match:")
    for g in names:
        print(f"  {g:8s} {sorted(team_names[g].values())}")

    folds = match_folds(len(games), 3, 0)
    leaks = fold_leakage(folds, games, teams)
    print("\nfolds used so far (match-level split):")
    for l in leaks:
        print(f"  fold {l['fold']}: test {l['test_games']}, teams also present in training matches: "
              f"{[team_names[g].get(t, t) for g in l['test_games'] for t in l['shared'] if t in team_names[g]] or 'none'}")
    if not any(l["shared"] for l in leaks):
        raise SystemExit("\nNo team appears on both sides of any fold, so team leakage cannot explain the result.")

    precompute_graph_data(games)
    precompute_tuned(games, grid, TUNED_PARAMS)
    datasets = [build_graph_data(g) for g in games]
    try:
        safe = team_safe_folds(games, teams, k=3, sizes=[len(d["frames"]) for d in datasets])
    except ValueError as e:
        raise SystemExit(f"\nCannot build a team-disjoint split: {e}")
    print("\nteam-safe folds:", [[names[i] for i in f] for f in safe])
    assert not any(l["shared"] for l in fold_leakage(safe, games, teams))

    path = PROC / "gnn_oof_teamsafe.parquet"
    if not path.exists():
        cross_validate_gnn(datasets, names, folds=safe, epochs=epochs, seed=0).to_parquet(path, index=False)

    table, _ = run_validation(games, grid, horizon_s=10, tuned=TUNED_PARAMS)
    for col, f in (("gnn_match", PROC / "gnn_oof_gnn_full.parquet"), ("gnn_team", path)):
        o = pd.read_parquet(f)[["game", "frame", "team", "gnn"]].rename(columns={"gnn": col})
        table = table.merge(o, on=["game", "frame", "team"], how="inner")
    rows = []
    for col, label in (("share_tuned", "Spearman + 5 s look-ahead"), ("gnn_match", "network, match-level folds"),
                       ("gnn_team", "network, team-disjoint folds")):
        lo, hi = bootstrap_auc(table, col)
        rows.append((label, auc(table[col], table["label"]), lo, hi))
    print(f"\n=== shot within 10 s, {len(table)} frames ===")
    print(pd.DataFrame(rows, columns=["score", "auc", "ci_low", "ci_high"]).round(3).to_string(index=False))
    for a, b in (("gnn_team", "share_tuned"), ("gnn_team", "gnn_match")):
        d, lo, hi, _ = paired_bootstrap(table, a, b, n_boot=300)
        print(f"{a} minus {b}: {d:+.4f} (95% interval {lo:+.4f} to {hi:+.4f})")