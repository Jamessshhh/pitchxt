"""Match-level fold assignment shared by the network, the gradient-boosted baseline and the tuning."""
import numpy as np


def match_folds(n_matches, k=3, seed=0):
    """Same assignment as tune.cross_validate: a seeded permutation of the matches dealt round-robin into k folds."""
    k = min(k, n_matches)
    order = np.random.default_rng(seed).permutation(n_matches)
    return [sorted(order[i::k].tolist()) for i in range(k)]