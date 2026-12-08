"""Source OpenF1 (https://openf1.org) : gratuite et sans compte pour les courses depuis 2023.

On assemble quatre endpoints au format commun des tours :
    laps          -> temps au tour, tour de sortie des stands
    stints        -> pneu et âge du pneu
    pit           -> tours d'entrée aux stands
    race_control  -> périodes de Safety Car, VSC et drapeau rouge
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.openf1.org/v1"
DEFAULT_CACHE = Path.home() / ".cache" / "pitwall-openf1"
REQUEST_TIMEOUT_S = 30
MIN_INTERVAL_S = 0.4  # politesse envers l'API gratuite
MAX_RETRIES = 3

# Codes identiques à ceux de FastF1, pour que `data.clean_laps` marche pareil
GREEN, SAFETY_CAR, RED_FLAG, VSC = "1", "4", "5", "6"

Fetcher = Callable[[str, dict], list[dict]]


class OpenF1Error(RuntimeError):
    pass


class OpenF1Client:
    """Petit client HTTP avec cache disque : chaque requête n'est faite qu'une fois."""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call = 0.0

    def __call__(self, endpoint: str, params: dict) -> list[dict]:
        cache_file = self.cache_dir / f"{endpoint}_{_params_hash(params)}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        data = self._get(endpoint, params)
        if data:  # une réponse vide peut venir d'une course pas encore publiée : on ne la fige pas
            cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data

    def _get(self, endpoint: str, params: dict) -> list[dict]:
        for attempt in range(MAX_RETRIES):
            self._wait_turn()
            resp = requests.get(f"{API_URL}/{endpoint}", params=params, timeout=REQUEST_TIMEOUT_S)
            if resp.status_code == 429:
                time.sleep(2 ** (attempt + 1))
                continue
            if resp.status_code == 404:
                return []  # OpenF1 répond 404 quand aucun résultat ne correspond
            resp.raise_for_status()
            return resp.json()
        raise OpenF1Error(f"OpenF1 refuse les requêtes ({endpoint}) : trop d'appels, réessaie plus tard.")

    def _wait_turn(self) -> None:
        delay = MIN_INTERVAL_S - (time.monotonic() - self._last_call)
        if delay > 0:
            time.sleep(delay)
        self._last_call = time.monotonic()


def _params_hash(params: dict) -> str:
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- séance


def list_races(year: int, fetch: Fetcher | None = None) -> list[dict]:
    """Courses (hors sprints) de la saison, dans l'ordre du calendrier."""
    fetch = fetch or OpenF1Client()
    races = [s for s in fetch("sessions", {"year": year, "session_name": "Race"}) if not s.get("is_cancelled")]
    return sorted(races, key=lambda s: s["date_start"])


def find_race_session(year: int, gp: str | int, fetch: Fetcher) -> dict:
    """Trouve la course (pas le sprint) par numéro de manche ou par nom de lieu/pays."""
    races = list_races(year, fetch)
    if not races:
        raise OpenF1Error(f"Aucune course trouvée pour {year}.")
    if isinstance(gp, int) or str(gp).isdigit():
        index = int(gp) - 1
        if not 0 <= index < len(races):
            raise OpenF1Error(f"Manche {gp} introuvable : {len(races)} courses en {year}.")
        return races[index]
    wanted = str(gp).lower()
    for race in races:
        names = (race.get("country_name"), race.get("location"), race.get("circuit_short_name"))
        if any(n and wanted in n.lower() for n in names):
            return race
    known = ", ".join(r["location"] for r in races)
    raise OpenF1Error(f"Grand Prix « {gp} » introuvable en {year}. Courses : {known}")


# --------------------------------------------------------------------------- assemblage


def load_race_laps(year: int, gp: str | int, fetch: Fetcher | None = None) -> pd.DataFrame:
    """Tours de la course au format commun (voir `pitwall.sources.LAP_COLUMNS`)."""
    fetch = fetch or OpenF1Client()
    session = find_race_session(year, gp, fetch)
    key = {"session_key": session["session_key"]}

    laps = pd.DataFrame(fetch("laps", key))
    if laps.empty:
        raise OpenF1Error("OpenF1 ne renvoie aucun tour pour cette course.")
    acronyms = {d["driver_number"]: d["name_acronym"] for d in fetch("drivers", key)}
    stints = pd.DataFrame(fetch("stints", key))
    pits = pd.DataFrame(fetch("pit", key))
    status_by_lap = track_status_by_lap(fetch("race_control", key), int(laps["lap_number"].max()))

    return build_laps(laps, stints, pits, acronyms, status_by_lap)


def build_laps(
    laps: pd.DataFrame,
    stints: pd.DataFrame,
    pits: pd.DataFrame,
    acronyms: dict[int, str],
    status_by_lap: dict[int, str],
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "DriverNumber": laps["driver_number"].astype(int),
            "LapNumber": laps["lap_number"].astype(float),
            "LapTimeS": pd.to_numeric(laps["lap_duration"], errors="coerce"),
        }
    )
    df["Driver"] = df["DriverNumber"].map(acronyms).fillna(df["DriverNumber"].astype(str))
    df["LapTime"] = pd.to_timedelta(df["LapTimeS"], unit="s")
    df["RaceTimeS"] = _race_time_at_lap_end(laps)
    df = df.join(_tyre_info(df, stints))

    pit_in = _pit_in_keys(pits)
    is_pit_in = [(n, int(lap)) in pit_in for n, lap in zip(df["DriverNumber"], df["LapNumber"], strict=True)]
    is_pit_out = laps["is_pit_out_lap"].fillna(False).astype(bool).to_numpy()
    df["PitInTime"] = pd.Series(pd.Timedelta(0), index=df.index).where(is_pit_in)
    df["PitOutTime"] = pd.Series(pd.Timedelta(0), index=df.index).where(is_pit_out)
    df["TrackStatus"] = df["LapNumber"].astype(int).map(status_by_lap).fillna(GREEN)
    df["Deleted"] = False
    return df.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def _race_time_at_lap_end(laps: pd.DataFrame) -> pd.Series:
    """Temps de course (s) à la fin de chaque tour, depuis une même origine pour tous.

    La fin d'un tour est le début du suivant ; pour le dernier tour on ajoute sa durée.
    Le temps du 1er tour, souvent absent dans OpenF1, n'est donc pas nécessaire.
    """
    starts = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    order = laps.assign(_start=starts).sort_values(["driver_number", "lap_number"])
    next_start = order.groupby("driver_number")["_start"].shift(-1)
    own_end = order["_start"] + pd.to_timedelta(pd.to_numeric(order["lap_duration"], errors="coerce"), unit="s")
    end = next_start.fillna(own_end)
    origin = starts.min()
    return ((end - origin).dt.total_seconds()).reindex(laps.index).to_numpy()


def _tyre_info(df: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Pneu, numéro de relais et âge du pneu (1 au premier tour d'un pneu neuf, comme FastF1)."""
    out = pd.DataFrame(index=df.index, columns=["Compound", "Stint", "TyreLife"], dtype=object)
    for stint in stints.itertuples():
        on_stint = (
            (df["DriverNumber"] == stint.driver_number)
            & (df["LapNumber"] >= stint.lap_start)
            & (df["LapNumber"] <= stint.lap_end)
        )
        age_at_start = 0 if pd.isna(stint.tyre_age_at_start) else stint.tyre_age_at_start
        out.loc[on_stint, "Compound"] = str(stint.compound).upper()
        out.loc[on_stint, "Stint"] = float(stint.stint_number)
        out.loc[on_stint, "TyreLife"] = age_at_start + df.loc[on_stint, "LapNumber"] - stint.lap_start + 1
    out["Stint"] = out["Stint"].astype(float)
    out["TyreLife"] = out["TyreLife"].astype(float)
    return out


def _pit_in_keys(pits: pd.DataFrame) -> set[tuple[int, int]]:
    if pits.empty:
        return set()
    return {(int(n), int(lap)) for n, lap in zip(pits["driver_number"], pits["lap_number"], strict=True)}


# --------------------------------------------------------------------------- neutralisations

_STARTS = (("VIRTUAL SAFETY CAR DEPLOYED", VSC), ("SAFETY CAR DEPLOYED", SAFETY_CAR))
_ENDS = ("VIRTUAL SAFETY CAR ENDING", "SAFETY CAR IN THIS LAP")


def track_status_by_lap(messages: list[dict], total_laps: int) -> dict[int, str]:
    """Statut de piste par tour, à partir des messages de la direction de course.

    Un tour touché, même partiellement, par une neutralisation est marqué.
    """
    status: dict[int, str] = {}
    active, since = None, None
    for msg in sorted(messages, key=lambda m: m.get("date") or ""):
        lap = msg.get("lap_number")
        if lap is None:
            continue
        text = (msg.get("message") or "").upper()
        if (msg.get("flag") or "").upper() == "RED":
            status[int(lap)] = RED_FLAG
            continue
        start = next((code for phrase, code in _STARTS if phrase in text), None)
        if start and active is None:
            active, since = start, int(lap)
        elif active and any(phrase in text for phrase in _ENDS):
            _mark(status, since, int(lap), active)
            active = None
    if active:
        _mark(status, since, total_laps, active)
    return status


def _mark(status: dict[int, str], first: int, last: int, code: str) -> None:
    for lap in range(first, last + 1):
        status.setdefault(lap, code)
