import pandas as pd
import pytest

from pitwall.data import clean_laps, estimate_pit_loss
from pitwall.sources import LAP_COLUMNS
from pitwall.sources.openf1_source import (
    GREEN,
    SAFETY_CAR,
    VSC,
    OpenF1Error,
    find_race_session,
    load_race_laps,
    track_status_by_lap,
)

SESSIONS = [
    {
        "session_key": 2,
        "location": "Monza",
        "country_name": "Italy",
        "circuit_short_name": "Monza",
        "date_start": "2025-09-07T13:00:00+00:00",
        "is_cancelled": False,
    },
    {
        "session_key": 1,
        "location": "Melbourne",
        "country_name": "Australia",
        "circuit_short_name": "Melbourne",
        "date_start": "2025-03-16T04:00:00+00:00",
        "is_cancelled": False,
    },
]
N_LAPS = 12
PIT_LAP = 5  # tour d'entrée aux stands du pilote 16


BASE_TIME = pd.Timestamp("2025-09-07T13:03:00", tz="UTC")


def _laps():
    rows = []
    elapsed = {16: 0.0, 1: 0.5}
    for number in (16, 1):
        for lap in range(1, N_LAPS + 1):
            t = 85.0 + 0.05 * lap
            if number == 16 and lap == PIT_LAP:
                t += 10
            if number == 16 and lap == PIT_LAP + 1:
                t += 12
            start = BASE_TIME + pd.Timedelta(seconds=elapsed[number])
            elapsed[number] += 86.0 if lap == 1 else t
            rows.append(
                {
                    "driver_number": number,
                    "lap_number": lap,
                    "date_start": start.isoformat(),
                    "lap_duration": None if lap == 1 else t,
                    "is_pit_out_lap": lap == 1 or (number == 16 and lap == PIT_LAP + 1),
                }
            )
    return rows


FAKE_API = {
    "sessions": SESSIONS,
    "laps": _laps(),
    "drivers": [{"driver_number": 16, "name_acronym": "LEC"}, {"driver_number": 1, "name_acronym": "VER"}],
    "stints": [
        {
            "driver_number": 16,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": PIT_LAP,
            "compound": "MEDIUM",
            "tyre_age_at_start": 0,
        },
        {
            "driver_number": 16,
            "stint_number": 2,
            "lap_start": PIT_LAP + 1,
            "lap_end": N_LAPS,
            "compound": "HARD",
            "tyre_age_at_start": 3,
        },
        {
            "driver_number": 1,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": N_LAPS,
            "compound": "HARD",
            "tyre_age_at_start": 0,
        },
    ],
    "pit": [{"driver_number": 16, "lap_number": PIT_LAP, "lane_duration": 21.0}],
    "race_control": [
        {"date": "2025-09-07T13:30:00", "lap_number": 9, "message": "SAFETY CAR DEPLOYED", "flag": None},
        {"date": "2025-09-07T13:33:00", "lap_number": 10, "message": "SAFETY CAR IN THIS LAP", "flag": None},
    ],
}


def fake_fetch(endpoint, params):
    return FAKE_API[endpoint]


@pytest.fixture
def laps():
    return load_race_laps(2025, "monza", fetch=fake_fetch)


def test_find_session_by_name_or_round():
    assert find_race_session(2025, "Italy", fake_fetch)["session_key"] == 2
    assert find_race_session(2025, 1, fake_fetch)["session_key"] == 1  # trié par date
    with pytest.raises(OpenF1Error):
        find_race_session(2025, "Bakou", fake_fetch)


def test_common_format(laps):
    assert set(LAP_COLUMNS) <= set(laps.columns)
    assert set(laps["Driver"]) == {"LEC", "VER"}


def test_tyre_life_counts_from_one_and_used_tyres(laps):
    lec = laps[laps["Driver"] == "LEC"].set_index("LapNumber")
    assert lec.loc[1, "TyreLife"] == 1
    assert lec.loc[PIT_LAP, "Compound"] == "MEDIUM"
    assert lec.loc[PIT_LAP + 1, "Compound"] == "HARD"
    assert lec.loc[PIT_LAP + 1, "TyreLife"] == 4  # pneu déjà utilisé 3 tours


def test_pit_laps_and_safety_car(laps):
    lec = laps[laps["Driver"] == "LEC"].set_index("LapNumber")
    assert pd.notna(lec.loc[PIT_LAP, "PitInTime"])
    assert pd.notna(lec.loc[PIT_LAP + 1, "PitOutTime"])
    assert lec.loc[9, "TrackStatus"] == SAFETY_CAR and lec.loc[11, "TrackStatus"] == GREEN


def test_works_with_cleaning_and_pit_loss(laps):
    clean = clean_laps(laps)
    assert not clean["LapNumber"].isin([1, 9, 10]).any()
    lec_clean = clean[clean["Driver"] == "LEC"]
    assert not lec_clean["LapNumber"].isin([PIT_LAP, PIT_LAP + 1]).any()
    assert estimate_pit_loss(laps)["median"] > 15


def test_vsc_open_until_end():
    msgs = [{"date": "a", "lap_number": 40, "message": "VIRTUAL SAFETY CAR DEPLOYED"}]
    assert track_status_by_lap(msgs, 42) == {40: VSC, 41: VSC, 42: VSC}


def test_race_time_is_cumulative_and_needs_no_lap_one_duration(laps):
    ver = laps[laps["Driver"] == "VER"].set_index("LapNumber")["RaceTimeS"]
    assert ver.is_monotonic_increasing
    assert ver.loc[2] - ver.loc[1] == pytest.approx(85.10)
    lec = laps[laps["Driver"] == "LEC"].set_index("LapNumber")["RaceTimeS"]
    assert lec.loc[1] == pytest.approx(86.0)  # fin du 1er tour = début du 2e
