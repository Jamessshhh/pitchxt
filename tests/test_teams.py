import pytest

from pitchxt.teams import components, fold_leakage, team_safe_folds, teams_by_game


def test_team_groups_and_team_safe_folds():
    teams = {"m1": {"a", "b"}, "m2": {"c", "d"}, "m3": {"b", "e"}, "m4": {"f", "g"}, "m5": {"h", "i"}}
    comps = components(teams)
    assert sorted(map(sorted, comps)) == [["m1", "m3"], ["m2"], ["m4"], ["m5"]]          # m1 and m3 share team b
    games = ["m1", "m2", "m3", "m4", "m5"]
    folds = team_safe_folds(games, teams, k=3)
    assert sorted(i for f in folds for i in f) == [0, 1, 2, 3, 4]
    assert all(not fl["shared"] for fl in fold_leakage(folds, games, teams))               # no team on both sides
    naive = [[0], [2], [1, 3, 4]]                                                            # puts m1 and m3 on opposite sides
    leaks = fold_leakage(naive, games, teams)
    assert leaks[0]["shared"] == ["b"] and leaks[1]["shared"] == ["b"] and leaks[2]["shared"] == []
    with pytest.raises(ValueError):
        team_safe_folds(["m1", "m3"], {"m1": {"a"}, "m3": {"a"}}, k=2)                      # one connected group, cannot split


def test_the_two_anonymised_metrica_games_are_kept_together():
    t = teams_by_game([1, 2])
    assert t == {"1": {"metrica"}, "2": {"metrica"}}
    assert len(components(t)) == 1                                                           # one group: they can never be split
    assert teams_by_game([1], names=True) == {"1": {"metrica": "metrica (anonymised)"}}