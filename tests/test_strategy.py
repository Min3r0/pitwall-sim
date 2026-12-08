from types import SimpleNamespace

import numpy as np
import pytest

from pitwall.fit import fit_race
from pitwall.optimize import best_strategies, undercut_scan
from pitwall.simulate import (
    FOLLOW_GAP_S,
    OVERTAKE_DELTA_S,
    UnsupportedRaceError,
    _resolve_traffic,
    prepare_race,
    simulate,
)
from pitwall.strategy import Strategy, generate_strategies, real_strategy
from pitwall.synthetic import make_race

SC_LAPS = (31, 32, 33)


@pytest.fixture(scope="module")
def race():
    laps = make_race(sc_laps=SC_LAPS)
    fit = fit_race(laps)
    return laps, fit


def _ctx(race, driver="D05"):
    laps, fit = race
    return prepare_race(laps, fit.model, fit.pit_loss["median"], driver)


# --------------------------------------------------------------------------- Strategy


def test_strategy_rules():
    assert Strategy(("MEDIUM", "HARD"), (20,)).is_legal(53)
    assert not Strategy(("HARD", "HARD"), (20,)).is_legal(53)  # un seul mélange
    assert not Strategy(("MEDIUM", "HARD"), (3,)).is_legal(53)  # relais trop court
    with pytest.raises(ValueError):
        Strategy(("MEDIUM", "HARD", "SOFT"), (30, 20))


def test_compound_and_label():
    s = Strategy(("MEDIUM", "HARD", "SOFT"), (15, 35))
    assert [s.compound_on_lap(lap) for lap in (15, 16, 35, 36)] == ["MEDIUM", "HARD", "HARD", "SOFT"]
    assert s.label() == "M 15→H 35→S"


def test_generated_strategies_are_all_legal():
    strategies = list(generate_strategies(30, max_stops=2, lap_step=2))
    assert strategies and all(s.is_legal(30) for s in strategies)
    assert {s.stops for s in strategies} == {1, 2}


def test_real_strategy_read_from_laps(race):
    laps, _ = race
    s = real_strategy(laps, "D00")
    assert s.compounds == ("MEDIUM", "HARD") and 18 <= s.pit_laps[0] <= 22


# --------------------------------------------------------------------------- simulation


def test_calibrated_real_strategy_matches_real_result(race):
    laps, _ = race
    ctx = _ctx(race)
    result = simulate(ctx, ctx.real_strategy)
    assert result.finish_time == pytest.approx(ctx.real_finish_time, abs=0.5)
    finish = laps[laps["LapNumber"] == ctx.total_laps].sort_values("RaceTimeS")
    assert abs(result.position - (list(finish["Driver"]).index("D05") + 1)) <= 1


def _traffic_ctx(rival_before, rival_after):
    times = np.array([[np.nan], [rival_before], [rival_after]])
    return SimpleNamespace(rival_times=times, neutral_lap_time={})


def test_slow_car_ahead_blocks_when_not_fast_enough():
    ctx = _traffic_ctx(rival_before=100.0, rival_after=190.0)  # rival : 90 s
    blocked = _resolve_traffic(ctx, 2, prev_end=100.5, tentative=100.5 + 89.8)
    assert blocked == pytest.approx(190.0 + FOLLOW_GAP_S)


def test_much_faster_car_overtakes():
    ctx = _traffic_ctx(rival_before=100.0, rival_after=190.0)
    our_lap = 90.0 - OVERTAKE_DELTA_S - 0.5
    assert _resolve_traffic(ctx, 2, prev_end=100.5, tentative=100.5 + our_lap) == pytest.approx(100.5 + our_lap)


def test_best_one_stop_uses_the_safety_car(race):
    best = best_strategies(_ctx(race), max_stops=1, top=1)
    assert best.loc[0, "strategy"].pit_laps[0] in SC_LAPS


def test_undercut_scan_covers_both_real_stops(race):
    laps, _ = race
    ctx = _ctx(race)
    scan = undercut_scan(ctx, laps, rival="D04", window=2)
    own, rival = ctx.real_strategy.pit_laps[0], real_strategy(laps, "D04").pit_laps[0]
    tested = set(scan["Arrêt au tour"])
    assert {own, rival} <= tested
    assert tested == set(range(min(own, rival) - 2, max(own, rival) + 3))
    assert scan.loc[scan["Arrêt au tour"] == own, "Réel"].item() == "←"


def test_undercut_gap_sign_matches_finishing_order(race):
    laps, _ = race
    ctx = _ctx(race)
    scan = undercut_scan(ctx, laps, rival="D04", window=2)
    rival_finish = ctx.rival_times[-1, ctx.rivals.index("D04")]
    for row in scan.itertuples(index=False):
        ahead = row[3] > 0
        finish = row[6]
        assert ahead == (finish < rival_finish)


def test_wet_tyre_driver_is_refused_with_clear_error(race):
    laps, fit = race
    wet = laps.copy()
    first_laps = (wet["Driver"] == "D05") & (wet["LapNumber"] <= 5)
    wet.loc[first_laps, "Compound"] = "INTERMEDIATE"
    with pytest.raises(UnsupportedRaceError, match="intermédiaires"):
        prepare_race(wet, fit.model, fit.pit_loss["median"], "D05")
    prepare_race(wet, fit.model, fit.pit_loss["median"], "D00")  # un pilote resté au sec passe


def test_unmodelled_dry_compound_is_refused(race):
    laps, fit = race
    model = fit.model
    reduced = type(model)(**{**model.__dict__, "deg": {k: v for k, v in model.deg.items() if k != "HARD"}})
    with pytest.raises(UnsupportedRaceError, match="hard"):
        prepare_race(laps, reduced, fit.pit_loss["median"], "D00")
