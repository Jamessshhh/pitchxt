"""Metrics beyond AUC for rare events: average precision, precision at the top of the ranking, Brier score
and calibration, each with a block bootstrap (frames close in time are not independent)."""
import numpy as np
import pandas as pd

from .validate import _blocks, auc


def _clean(score, label):
    s = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=bool)
    ok = ~np.isnan(s)
    return s[ok], y[ok]


def average_precision(score, label):
    """Area under the precision-recall curve (average precision). Chance level is the base rate."""
    s, y = _clean(score, label)
    n_pos = int(y.sum())
    if n_pos == 0:
        return np.nan
    ys = y[np.argsort(-s, kind="stable")]
    precision = np.cumsum(ys) / (np.arange(len(ys)) + 1)
    return float((precision * ys).sum() / n_pos)


def precision_at(score, label, fraction):
    """Share of the top `fraction` of scores that are real positives."""
    s, y = _clean(score, label)
    k = max(1, int(np.ceil(fraction * len(s))))
    return float(y[np.argsort(-s, kind="stable")[:k]].mean())


def lift_at(score, label, fraction):
    """Precision in the top `fraction` divided by the base rate (how many times better than guessing)."""
    _s, y = _clean(score, label)
    return precision_at(score, label, fraction) / y.mean() if y.any() else np.nan


def brier(prob, label):
    s, y = _clean(prob, label)
    return float(np.mean((s - y) ** 2))


def brier_skill(prob, label):
    """1 minus the Brier score relative to always predicting the base rate (0 = no better, 1 = perfect)."""
    s, y = _clean(prob, label)
    ref = y.mean() * (1 - y.mean())
    return float(1 - np.mean((s - y) ** 2) / ref) if ref > 0 else np.nan


def calibration_table(prob, label, bins=10):
    """Mean predicted probability against the observed rate in equal-count bins of the prediction."""
    s, y = _clean(prob, label)
    cut = pd.qcut(pd.Series(s), q=bins, duplicates="drop")
    df = pd.DataFrame({"p": s, "y": y, "bin": cut})
    out = df.groupby("bin", observed=True).agg(mean_predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return out.reset_index(drop=True)


def _groups(table, block_frames):
    block = _blocks(table, block_frames)
    order = np.argsort(block, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(block[order])) + 1)


def bootstrap_stat(table, col, fn, block_frames=1500, n_boot=300, seed=0):
    """95% interval of fn(score, label) from resampling 60-second blocks."""
    rng = np.random.default_rng(seed)
    score, label = table[col].to_numpy(), table["label"].to_numpy()
    groups = _groups(table, block_frames)
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(fn(score[idx], label[idx]))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def paired_stat_diff(table, col_a, col_b, fn, block_frames=1500, n_boot=300, seed=0):
    """fn(a) - fn(b) on the same resampled blocks: (difference, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    a, b, label = table[col_a].to_numpy(), table[col_b].to_numpy(), table["label"].to_numpy()
    groups = _groups(table, block_frames)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        diffs.append(fn(a[idx], label[idx]) - fn(b[idx], label[idx]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return fn(a, label) - fn(b, label), lo, hi


def metric_summary(table, columns, fractions=(0.01, 0.02, 0.05), n_boot=200, block_frames=1500):
    """One row per score: AUC, average precision (with interval), and precision / lift in the top fractions.
    columns: {column name: display name}."""
    rows = []
    for col, name in columns.items():
        lo, hi = bootstrap_stat(table, col, average_precision, block_frames, n_boot)
        row = {"score": name, "auc": auc(table[col], table["label"]), "ap": average_precision(table[col], table["label"]),
               "ap_lo": lo, "ap_hi": hi}
        for f in fractions:
            row[f"precision@{f:.0%}"] = precision_at(table[col], table["label"], f)
        row["lift@2%"] = lift_at(table[col], table["label"], 0.02)
        rows.append(row)
    return pd.DataFrame(rows)


def stratified_auc(table, columns, by, edges, labels):
    """AUC of each score within bands of another column (for example where the ball is on the pitch)."""
    rows = []
    for (lo, hi), lab in zip(zip(edges[:-1], edges[1:]), labels):
        sub = table[(table[by] >= lo) & (table[by] < hi)]
        rows.append({"stratum": lab, "frames": len(sub), "positive": int(sub["label"].sum()),
                     "base_rate": float(sub["label"].mean()) if len(sub) else np.nan,
                     **{name: auc(sub[col], sub["label"]) for col, name in columns.items()}})
    return pd.DataFrame(rows)