"""Étape 4 : meilleure stratégie course par course sur toute une saison, pour un pilote.

Chaque course est analysée indépendamment (étapes 1 et 2), puis le résultat est
mis en cache sur disque : relancer la saison ne recalcule que les courses nouvelles.

Exemple :
    python -m pitwall.season --year 2025 --driver LEC
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .analysis import analyse
from .simulate import UnsupportedRaceError
from .sources import DEFAULT_SOURCE, SOURCES, load_race_laps

DEFAULT_CACHE = Path.home() / ".cache" / "pitwall-results"
SEASON_LAP_STEP = 2  # un tour d'arrêt sur deux : saison ~2x plus rapide, écart négligeable
POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

STATUS_OK = "ok"
STATUS_WET = "pluie"
STATUS_ABSENT = "absent"
STATUS_ERROR = "erreur"

LapLoader = Callable[[int, str], pd.DataFrame]
Progress = Callable[[int, int, str], None]


def points(position: int | None) -> int:
    return POINTS.get(position or 0, 0)


@dataclass
class RaceOutcome:
    round: int
    gp: str
    status: str
    detail: str = ""
    real_strategy: str = ""
    real_position: int | None = None
    best_strategy: str = ""
    best_position: int | None = None
    time_gain_s: float | None = None

    @property
    def places_gained(self) -> int:
        if self.real_position is None or self.best_position is None:
            return 0
        return self.real_position - self.best_position

    @property
    def points_gained(self) -> int:
        return points(self.best_position) - points(self.real_position) if self.status == STATUS_OK else 0


def analyse_race(laps: pd.DataFrame, round_no: int, gp: str, driver: str, lap_step: int) -> RaceOutcome:
    if driver not in set(laps["Driver"]):
        return RaceOutcome(round_no, gp, STATUS_ABSENT, f"{driver} n'a pas pris part à la course.")
    try:
        a = analyse(laps, driver, lap_step=lap_step, top=1)
    except UnsupportedRaceError as exc:
        return RaceOutcome(round_no, gp, STATUS_WET, str(exc))
    except ValueError as exc:
        return RaceOutcome(round_no, gp, STATUS_ERROR, str(exc))
    return RaceOutcome(
        round=round_no,
        gp=gp,
        status=STATUS_OK,
        real_strategy=a.real.strategy.label(),
        real_position=a.real.position,
        best_strategy=a.best.strategy.label(),
        best_position=a.best.position,
        time_gain_s=round(a.time_gain, 2),
    )


class ResultCache:
    """Un fichier JSON par (source, saison, course, pilote, réglages)."""

    def __init__(self, directory: str | Path = DEFAULT_CACHE):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: tuple) -> Path:
        safe = "_".join(str(k).replace(" ", "-").replace("/", "-") for k in key)
        return self.directory / f"{safe}.json"

    def get(self, key: tuple) -> RaceOutcome | None:
        path = self._path(key)
        if not path.exists():
            return None
        return RaceOutcome(**json.loads(path.read_text(encoding="utf-8")))

    def put(self, key: tuple, outcome: RaceOutcome) -> None:
        if outcome.status != STATUS_ERROR:  # une erreur (réseau...) sera retentée
            self._path(key).write_text(json.dumps(asdict(outcome)), encoding="utf-8")


def analyse_season(
    year: int,
    driver: str,
    races: list[str],
    loader: LapLoader,
    source: str = DEFAULT_SOURCE,
    lap_step: int = SEASON_LAP_STEP,
    cache: ResultCache | None = None,
    progress: Progress | None = None,
) -> pd.DataFrame:
    """Analyse chaque course de `races` (ordre du calendrier) et renvoie le bilan."""
    outcomes = []
    for round_no, gp in enumerate(races, start=1):
        if progress:
            progress(round_no, len(races), gp)
        key = (source, year, round_no, gp, driver, lap_step)
        outcome = cache.get(key) if cache else None
        if outcome is None:
            outcome = _analyse_one(loader, year, round_no, gp, driver, lap_step)
            if cache:
                cache.put(key, outcome)
        outcomes.append(outcome)
    return season_table(outcomes)


def _analyse_one(loader: LapLoader, year: int, round_no: int, gp: str, driver: str, lap_step: int) -> RaceOutcome:
    try:
        laps = loader(year, gp)
    except Exception as exc:  # réseau, course pas encore publiée...
        return RaceOutcome(round_no, gp, STATUS_ERROR, f"Chargement impossible : {exc}")
    return analyse_race(laps, round_no, gp, driver, lap_step)


def season_table(outcomes: list[RaceOutcome]) -> pd.DataFrame:
    rows = [
        {
            "Manche": o.round,
            "Grand Prix": o.gp,
            "Statut": o.status,
            "Stratégie réelle": o.real_strategy,
            "Place réelle": o.real_position,
            "Meilleure stratégie": o.best_strategy,
            "Meilleure place": o.best_position,
            "Places gagnées": o.places_gained,
            "Points réels": points(o.real_position) if o.status == STATUS_OK else None,
            "Points optimaux": points(o.best_position) if o.status == STATUS_OK else None,
            "Temps gagné (s)": -o.time_gain_s if o.time_gain_s is not None else None,
            "Détail": o.detail,
        }
        for o in outcomes
    ]
    return pd.DataFrame(rows)


def season_summary(table: pd.DataFrame) -> dict:
    ok = table[table["Statut"] == STATUS_OK]
    return {
        "courses analysées": len(ok),
        "courses ignorées": len(table) - len(ok),
        "points réels": int(ok["Points réels"].sum()),
        "points optimaux": int(ok["Points optimaux"].sum()),
        "places gagnées": int(ok["Places gagnées"].sum()),
        "courses améliorées": int((ok["Places gagnées"] > 0).sum()),
    }


# --------------------------------------------------------------------------- ligne de commande


def main(argv=None) -> None:
    from .sources.openf1_source import list_races

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--driver", required=True)
    ap.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    ap.add_argument("--lap-step", type=int, default=SEASON_LAP_STEP)
    args = ap.parse_args(argv)

    races = [r["location"] for r in list_races(args.year)]
    table = analyse_season(
        args.year,
        args.driver,
        races,
        loader=lambda year, gp: load_race_laps(year, gp, source=args.source),
        source=args.source,
        lap_step=args.lap_step,
        cache=ResultCache(),
        progress=lambda i, n, gp: print(f"[{i}/{n}] {gp}…", flush=True),
    )
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.drop(columns="Détail").to_string(index=False))
    print("\nBilan :", ", ".join(f"{k} {v}" for k, v in season_summary(table).items()))


if __name__ == "__main__":
    main()
