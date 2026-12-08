"""Chargement des données de course avec FastF1 et nettoyage des tours."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
# Codes TrackStatus FastF1 : 4 = Safety Car, 5 = drapeau rouge, 6/7 = VSC
NEUTRALISED = set("4567")

DEFAULT_CACHE = Path.home() / ".cache" / "pitwall-fastf1"


def load_race(year: int, gp: str | int, cache_dir: str | Path = DEFAULT_CACHE):
    """Charge la course (session 'R') d'un Grand Prix. Retourne la session FastF1."""
    import fastf1

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    session = fastf1.get_session(year, gp, "R")
    session.load(telemetry=False, weather=False, messages=False)
    return session


def laps_frame(session) -> pd.DataFrame:
    """Tours de la session en DataFrame simple, avec le temps au tour en secondes."""
    laps = pd.DataFrame(session.laps).copy()
    laps["LapTimeS"] = laps["LapTime"].dt.total_seconds()
    laps["TrackStatus"] = laps["TrackStatus"].fillna("").astype(str)
    return laps


def _is_green(status: str) -> bool:
    return not (set(status) & NEUTRALISED)


def clean_laps(laps: pd.DataFrame, slow_factor: float = 1.07) -> pd.DataFrame:
    """Garde les tours représentatifs du rythme : pneus secs, sans arrêt, sous drapeau vert.

    Retire le premier tour, les tours d'entrée et de sortie des stands, les tours
    neutralisés (SC/VSC/rouge) et les tours plus lents que `slow_factor` fois la
    médiane du pilote (trafic, erreur, dégât...).
    """
    df = laps.copy()
    mask = (
        df["LapTimeS"].notna()
        & df["Compound"].isin(DRY_COMPOUNDS)
        & df["TyreLife"].notna()
        & (df["LapNumber"] > 1)
        & df["PitInTime"].isna()
        & df["PitOutTime"].isna()
        & df["TrackStatus"].map(_is_green)
    )
    if "Deleted" in df:
        mask &= ~df["Deleted"].fillna(False).astype(bool)
    df = df[mask]
    med = df.groupby("Driver")["LapTimeS"].transform("median")
    df = df[df["LapTimeS"] <= med * slow_factor]
    return df.reset_index(drop=True)


def estimate_pit_loss(laps: pd.DataFrame, window: int = 4) -> dict:
    """Estime le temps perdu par un arrêt au stand.

    Pour chaque arrêt sous drapeau vert : (tour d'entrée + tour de sortie)
    moins deux fois le temps médian des tours propres du pilote autour de l'arrêt.
    Retourne la médiane sur tous les arrêts et le détail.
    """
    clean = clean_laps(laps)
    rows = []
    in_laps = laps[laps["PitInTime"].notna() & laps["LapTimeS"].notna()]
    for _, lap in in_laps.iterrows():
        drv, n = lap["Driver"], lap["LapNumber"]
        out = laps[(laps["Driver"] == drv) & (laps["LapNumber"] == n + 1)]
        if out.empty or pd.isna(out["LapTimeS"].iloc[0]):
            continue
        out = out.iloc[0]
        if not (_is_green(lap["TrackStatus"]) and _is_green(out["TrackStatus"])):
            continue
        ref = clean[(clean["Driver"] == drv) & (clean["LapNumber"].between(n - window, n + 1 + window))]
        if len(ref) < 2:
            continue
        loss = lap["LapTimeS"] + out["LapTimeS"] - 2 * ref["LapTimeS"].median()
        rows.append({"Driver": drv, "Lap": int(n), "PitLossS": float(loss)})
    detail = pd.DataFrame(rows, columns=["Driver", "Lap", "PitLossS"])
    median = float(detail["PitLossS"].median()) if len(detail) else float("nan")
    return {"median": median, "detail": detail}


def total_laps(laps: pd.DataFrame) -> int:
    return int(np.nanmax(laps["LapNumber"]))
