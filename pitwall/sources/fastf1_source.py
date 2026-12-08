"""Source FastF1 : demande un compte F1TV Access depuis octobre 2026."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_CACHE = Path.home() / ".cache" / "pitwall-fastf1"


def load_race_laps(year: int, gp: str | int, cache_dir: str | Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Tours de la course au format commun (voir `pitwall.sources.LAP_COLUMNS`)."""
    import fastf1

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache_dir))
    session = fastf1.get_session(year, gp, "R")
    session.load(telemetry=False, weather=False, messages=False)
    return _to_common_format(session.laps)


def _to_common_format(laps) -> pd.DataFrame:
    df = pd.DataFrame(laps).copy()
    df["LapTimeS"] = df["LapTime"].dt.total_seconds()
    df["RaceTimeS"] = df["Time"].dt.total_seconds()  # heure de séance à la fin du tour
    df["TrackStatus"] = df["TrackStatus"].fillna("").astype(str)
    return df
