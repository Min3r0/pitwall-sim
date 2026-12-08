"""Sources de données de course, toutes ramenées au même format de tours.

Colonnes communes (noms FastF1) : voir `LAP_COLUMNS`.
"""

from __future__ import annotations

import pandas as pd

LAP_COLUMNS = [
    "Driver",
    "LapNumber",
    "LapTime",
    "LapTimeS",
    "RaceTimeS",  # temps écoulé à la fin du tour, origine commune à tous les pilotes
    "Compound",
    "TyreLife",
    "Stint",
    "PitInTime",
    "PitOutTime",
    "TrackStatus",
    "Deleted",
]
SOURCES = ("openf1", "fastf1")
DEFAULT_SOURCE = "openf1"


def load_race_laps(year: int, gp: str | int, source: str = DEFAULT_SOURCE) -> pd.DataFrame:
    if source == "openf1":
        from .openf1_source import load_race_laps as load
    elif source == "fastf1":
        from .fastf1_source import load_race_laps as load
    else:
        raise ValueError(f"Source inconnue : {source}. Choix : {', '.join(SOURCES)}")
    return load(year, gp)
