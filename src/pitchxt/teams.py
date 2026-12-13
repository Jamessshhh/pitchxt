"""Which teams played in which match, and folds that keep every team on one side of a train/test split."""
from .dfl import DFL_DIR, _find
from .matches import source_of


def dfl_teams(match_id, data_dir=DFL_DIR):
    """{team_id: team name} for a DFL match (read through kloppy from the small match and event files)."""
    from kloppy import sportec

    meta = _find(data_dir, "DFL_02_01_matchinformation_*_DFL-MAT-{match_id}.xml", match_id)
    evt = _find(data_dir, "DFL_03_02_events_raw_*_DFL-MAT-{match_id}.xml", match_id)
    ds = sportec.load_event(event_data=str(evt), meta_data=str(meta))
    return {t.team_id: t.name for t in ds.metadata.teams}


def teams_by_game(games, names=False):
    """Team ids per match. The Metrica games are anonymised, so they share one token: the conservative choice,
    which keeps them together."""
    out = {}
    for g in games:
        if source_of(g) == "dfl":
            t = dfl_teams(g)
            out[str(g)] = t if names else set(t)
        else:
            out[str(g)] = {"metrica": "metrica (anonymised)"} if names else {"metrica"}
    return out


def components(teams):
    """Groups of matches connected by a shared team. teams: {game: set of team ids}."""
    games = list(teams)
    parent = {g: g for g in games}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    owner = {}
    for g in games:
        for t in teams[g]:
            if t in owner:
                parent[find(g)] = find(owner[t])
            else:
                owner[t] = g
    groups = {}
    for g in games:
        groups.setdefault(find(g), []).append(g)
    return list(groups.values())


def team_safe_folds(games, teams, k=3, sizes=None):
    """Assign whole connected components of matches to k folds (largest first, to the lightest fold), so no team
    appears in both training and test. Returns folds as lists of indices into `games`."""
    games = [str(g) for g in games]
    comps = components({g: teams[g] for g in games})
    if len(comps) < k:
        raise ValueError(f"only {len(comps)} groups of matches are team-disjoint, cannot make {k} folds")
    weight = {g: (sizes[i] if sizes else 1) for i, g in enumerate(games)}
    comps.sort(key=lambda c: -sum(weight[g] for g in c))
    folds, load = [[] for _ in range(k)], [0] * k
    for comp in comps:
        f = load.index(min(load))
        folds[f] += [games.index(g) for g in comp]
        load[f] += sum(weight[g] for g in comp)
    return [sorted(f) for f in folds]


def fold_leakage(folds, games, teams):
    """For each fold, the teams that appear both in its test matches and in its training matches."""
    games = [str(g) for g in games]
    out = []
    for fi, test in enumerate(folds):
        test_teams = set().union(*(teams[games[i]] for i in test))
        train_teams = set().union(*(teams[games[i]] for i in range(len(games)) if i not in test))
        out.append({"fold": fi, "test_games": [games[i] for i in test], "shared": sorted(test_teams & train_teams)})
    return out