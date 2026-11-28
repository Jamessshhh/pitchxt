"""All scores on SkillCorner frames where tracking is good (at least 16 or 20 of 22 players actually seen),
using the network trained by gnn_external.py (all players, nothing refitted). Predictions only, no training.

python scripts/well_tracked_comparison.py"""
from pathlib import Path

import pandas as pd
import torch

from pitchxt import fit_xt
from pitchxt.data import load_actions
from pitchxt.external import external_labelled_table, well_tracked_report
from pitchxt.gnn import PitchGAT, make_rows, predict, prediction_table
from pitchxt.gnn_data import build_graph_data_sc
from pitchxt.skillcorner import downloaded_skillcorner
from pitchxt.validate import TUNED_PARAMS

if __name__ == "__main__":
    path = Path("data/processed/gnn_model.pt")
    if not path.exists():
        raise SystemExit("data/processed/gnn_model.pt not found: run scripts/gnn_external.py first.")
    grid = fit_xt(load_actions(43, 106))
    sc_ids = downloaded_skillcorner()
    model = PitchGAT()
    model.load_state_dict(torch.load(path))

    parts = []
    for m in sc_ids:
        nodes, mask, _, meta = make_rows(build_graph_data_sc(m))
        parts.append(prediction_table(m, meta, predict(model, nodes, mask)))
    preds = pd.concat(parts, ignore_index=True)[["game", "frame", "team", "gnn"]]

    for h in (5, 10):
        table = external_labelled_table(sc_ids, grid, TUNED_PARAMS, horizon_s=h)
        table = table.merge(preds, on=["game", "frame", "team"], how="inner")
        aucs, paired = well_tracked_report(table)
        print(f"\n=== shot within {h} s, frames where at least N players were actually detected ===")
        print(aucs.round(3).to_string(index=False))
        print("\npaired differences (95% intervals, 60-second blocks):")
        print(paired.round(3).to_string(index=False))