"""Gradient-boosted trees on engineered features: the non-deep baseline for the graph network.

Settings are fixed in advance and never tuned on a test fold."""
import numpy as np
import pandas as pd


def fit_predict(x_train, y_train, x_test, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                                         l2_regularization=1.0, early_stopping=False, random_state=seed)
    clf.fit(x_train, np.asarray(y_train, dtype=bool))
    return clf.predict_proba(x_test)[:, 1]


def cross_validate_gbm(table, feature_cols, label_col, folds, game_order, seed=0):
    """Out-of-fold predictions. table has a string 'game' column; folds are lists of indices into game_order."""
    pred = pd.Series(np.nan, index=table.index, dtype=float)
    for test in folds:
        is_test = table["game"].isin({str(game_order[i]) for i in test})
        pred[is_test] = fit_predict(table.loc[~is_test, feature_cols], table.loc[~is_test, label_col],
                                    table.loc[is_test, feature_cols], seed)
    return pred