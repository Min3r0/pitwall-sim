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
    fastf1.Cache.configure(cache_dir=str(cache_dir))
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
    by_key = laps.set_index(["Driver", "LapNumber"])
    in_laps = laps[laps["PitInTime"].notna() & laps["LapTimeS"].notna()]
    rows = []
    for _, in_lap in in_laps.iterrows():
        loss = _single_stop_loss(in_lap, by_key, clean, window)
        if loss is not None:
            rows.append({"Driver": in_lap["Driver"], "Lap": int(in_lap["LapNumber"]), "PitLossS": loss})
    detail = pd.DataFrame(rows, columns=["Driver", "Lap", "PitLossS"])
    median = float(detail["PitLossS"].median()) if len(detail) else float("nan")
    return {"median": median, "detail": detail}


def _single_stop_loss(in_lap: pd.Series, by_key: pd.DataFrame, clean: pd.DataFrame, window: int) -> float | None:
    """Perte d'un arrêt, ou None s'il n'est pas mesurable (neutralisation, données manquantes)."""
    driver, lap_no = in_lap["Driver"], in_lap["LapNumber"]
    key = (driver, lap_no + 1)
    if key not in by_key.index:
        return None
    out_lap = by_key.loc[key]
    if isinstance(out_lap, pd.DataFrame):  # doublon éventuel dans les données
        out_lap = out_lap.iloc[0]
    if pd.isna(out_lap["LapTimeS"]):
        return None
    if not (_is_green(in_lap["TrackStatus"]) and _is_green(out_lap["TrackStatus"])):
        return None
    nearby = clean[(clean["Driver"] == driver) & clean["LapNumber"].between(lap_no - window, lap_no + 1 + window)]
    if len(nearby) < 2:
        return None
    return float(in_lap["LapTimeS"] + out_lap["LapTimeS"] - 2 * nearby["LapTimeS"].median())


def total_laps(laps: pd.DataFrame) -> int:
    return int(np.nanmax(laps["LapNumber"]))
