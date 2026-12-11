import pytest

from pitwall.season import (
    STATUS_ABSENT,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_WET,
    ResultCache,
    analyse_season,
    points,
    season_summary,
)
from pitwall.synthetic import make_race

RACES = ["Sec A", "Sec B", "Pluie", "Panne réseau"]


def fake_loader(year, gp):
    if gp == "Panne réseau":
        raise ConnectionError("API indisponible")
    laps = make_race(seed=RACES.index(gp))
    if gp == "Pluie":
        laps.loc[(laps["Driver"] == "D05") & (laps["LapNumber"] <= 4), "Compound"] = "INTERMEDIATE"
    return laps


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    cache = ResultCache(tmp_path_factory.mktemp("cache"))
    return analyse_season(2025, "D05", RACES, fake_loader, lap_step=3, cache=cache)


def test_points_table():
    assert [points(p) for p in (1, 2, 10, 11, None)] == [25, 18, 1, 0, 0]


def test_each_race_gets_a_status(table):
    assert list(table["Statut"]) == [STATUS_OK, STATUS_OK, STATUS_WET, STATUS_ERROR]
    assert table.loc[3, "Détail"].startswith("Chargement impossible")


def test_best_never_worse_and_summary_adds_up(table):
    ok = table[table["Statut"] == STATUS_OK]
    assert (ok["Meilleure place"] <= ok["Place réelle"]).all()
    summary = season_summary(table)
    assert summary["courses analysées"] == 2 and summary["courses ignorées"] == 2
    assert summary["points optimaux"] >= summary["points réels"]


def test_absent_driver():
    out = analyse_season(2025, "XXX", ["Sec A"], fake_loader, lap_step=3)
    assert out.loc[0, "Statut"] == STATUS_ABSENT


def test_cache_skips_recomputation_but_not_errors(tmp_path):
    cache = ResultCache(tmp_path)
    calls = []

    def counting_loader(year, gp):
        calls.append(gp)
        return fake_loader(year, gp)

    for _ in range(2):
        analyse_season(2025, "D05", ["Sec A", "Panne réseau"], counting_loader, lap_step=3, cache=cache)
    assert calls.count("Sec A") == 1  # mis en cache
    assert calls.count("Panne réseau") == 2  # erreur retentée
