import numpy as np
import pandas as pd

from pitchxt.metrics import (
    average_precision,
    bootstrap_stat,
    brier,
    brier_skill,
    calibration_table,
    lift_at,
    metric_summary,
    paired_stat_diff,
    precision_at,
    stratified_auc,
)


def test_average_precision_precision_at_and_lift():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    assert average_precision(np.arange(10)[::-1], y) == 1.0                    # positives ranked first
    assert average_precision(np.arange(10), y) < 0.3                           # positives ranked last
    assert precision_at(np.arange(10)[::-1], y, 0.2) == 1.0 and precision_at(np.arange(10)[::-1], y, 0.4) == 0.5
    assert lift_at(np.arange(10)[::-1], y, 0.2) == 5.0
    assert average_precision([np.nan, 0.9, 0.1], [True, True, False]) == 1.0   # missing scores are ignored
    rng = np.random.default_rng(0)
    big = rng.random(20000) < 0.05
    assert abs(average_precision(rng.random(20000), big) - 0.05) < 0.02       # chance level is the base rate


def test_brier_score_skill_and_calibration():
    y = np.array([1, 0, 1, 0], dtype=bool)
    assert brier([1, 0, 1, 0], y) == 0.0 and brier([0.5] * 4, y) == 0.25
    assert brier_skill([0.5] * 4, y) == 0.0 and brier_skill([1, 0, 1, 0], y) == 1.0
    rng = np.random.default_rng(1)
    p = rng.random(30000)
    outcome = rng.random(30000) < p                                            # perfectly calibrated by construction
    cal = calibration_table(p, outcome, bins=10)
    assert len(cal) == 10 and np.abs(cal["mean_predicted"] - cal["observed"]).max() < 0.03 and cal["n"].sum() == 30000


def test_block_bootstrap_intervals_and_paired_differences():
    rng = np.random.default_rng(2)
    n = 4000
    label = rng.random(n) < 0.2
    table = pd.DataFrame({"game": "1", "frame": np.arange(n) * 25, "label": label,
                          "good": label + rng.normal(0, 0.7, n), "bad": rng.normal(0, 1, n)})
    lo, hi = bootstrap_stat(table, "good", average_precision, n_boot=100)
    assert lo < average_precision(table["good"], label) < hi and lo > 0.2
    d, dlo, _dhi = paired_stat_diff(table, "good", "bad", average_precision, n_boot=100)
    assert d > 0.2 and dlo > 0


def test_metric_summary_and_stratified_auc():
    rng = np.random.default_rng(4)
    n = 6000
    label = rng.random(n) < 0.05
    table = pd.DataFrame({"game": "1", "frame": np.arange(n) * 25, "label": label, "zone": rng.uniform(-50, 50, n),
                          "good": label + rng.normal(0, 0.8, n), "bad": rng.normal(0, 1, n)})
    out = metric_summary(table, {"good": "good", "bad": "bad"}, n_boot=50)
    assert list(out["score"]) == ["good", "bad"] and out["auc"].iloc[0] > 0.8 > out["auc"].iloc[1] - 0.2
    assert out["ap"].iloc[0] > out["ap"].iloc[1] and out["lift@2%"].iloc[0] > 3 and out["ap_lo"].iloc[0] < out["ap"].iloc[0] < out["ap_hi"].iloc[0]
    strata = stratified_auc(table, {"good": "good"}, "zone", [-50, 0, 50], ["low", "high"])
    assert list(strata["stratum"]) == ["low", "high"] and strata["frames"].sum() == n and (strata["good"] > 0.8).all()