import plotly.graph_objects as go
import pytest

from pitwall.analysis import analyse, drivers_by_finish, stints, undercut
from pitwall.dashboard import charts, theme
from pitwall.strategy import Strategy
from pitwall.synthetic import make_race


@pytest.fixture(scope="module")
def laps():
    return make_race()


@pytest.fixture(scope="module")
def analysis(laps):
    theme.register_plotly_template()
    return analyse(laps, "D05", max_stops=1)


def test_drivers_sorted_by_real_finish(laps):
    order = drivers_by_finish(laps)
    finish = laps[laps["LapNumber"] == laps["LapNumber"].max()].sort_values("RaceTimeS")
    assert order == list(finish["Driver"])


def test_best_is_never_worse_than_real(analysis):
    assert analysis.best.position <= analysis.real.position
    assert analysis.time_gain <= 0.01
    assert analysis.places_gained >= 0


def test_stints_cover_the_whole_race():
    assert stints(Strategy(("MEDIUM", "HARD"), (20,)), 53) == [("MEDIUM", 1, 20), ("HARD", 21, 53)]


def test_every_chart_builds(analysis, laps):
    real_laps = laps[laps["Driver"] == "D05"]
    scan = undercut(analysis, laps, "D04")
    figures = [
        charts.lap_times(analysis.real, analysis.best, real_laps),
        charts.positions(analysis.real, analysis.best),
        charts.strategy_timeline([("Réelle", analysis.real), ("Optimale", analysis.best)], 53),
        charts.undercut_gaps(scan, "D04"),
        charts.degradation(analysis.fit.model),
    ]
    for fig in figures:
        assert isinstance(fig, go.Figure) and fig.data


def test_season_chart_builds():
    from pitwall.season import RaceOutcome, season_table

    table = season_table(
        [
            RaceOutcome(1, "A", "ok", real_strategy="M 20→H", real_position=4, best_strategy="M 18→H", best_position=3),
            RaceOutcome(2, "B", "pluie", "inters"),
        ]
    )
    fig = charts.season_positions(table)
    assert isinstance(fig, go.Figure) and fig.data
