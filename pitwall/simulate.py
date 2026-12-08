"""Simulation d'une course pour un pilote, face aux vraies courses de ses rivaux.

Principe :
    - Les rivaux refont exactement leur vraie course (temps de passage réels).
    - Le pilote choisi garde son vrai 1er tour (départ, grille), puis chaque tour
      vient du modèle (carburant, pneu, âge) selon la stratégie testée.
    - Sous Safety Car / VSC, il roule au temps réel médian du peloton et un arrêt
      coûte moins cher (SC_PIT_LOSS_FACTOR).
    - Dépassement : pour passer une voiture, il faut être plus rapide qu'elle d'au
      moins OVERTAKE_DELTA_S sur le tour ; sinon on reste derrière, à FOLLOW_GAP_S.
    - Un biais par tour calibre le modèle pour que la vraie stratégie du pilote
      redonne son vrai temps de course.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import NEUTRALISED, total_laps, wet_laps_by_driver
from .model import LapTimeModel
from .strategy import Strategy, real_strategy

OVERTAKE_DELTA_S = 0.6
FOLLOW_GAP_S = 0.4
SC_PIT_LOSS_FACTOR = 0.55
CALIBRATION_ROUNDS = 3


class UnsupportedRaceError(ValueError):
    """Course que le simulateur ne sait pas encore traiter (pluie, pneu non modélisé)."""


@dataclass
class RaceContext:
    driver: str
    model: LapTimeModel
    pit_loss: float
    total_laps: int
    rivals: list[str]
    rival_times: np.ndarray  # [tour, rival] temps de course en fin de tour (index 0 inutilisé)
    driver_lap1_end: float
    start_tyre_age: int
    neutral_lap_time: dict[int, float]  # tour neutralisé -> temps médian réel du peloton
    real_strategy: Strategy
    real_finish_time: float
    calibration: float = 0.0


@dataclass
class SimResult:
    strategy: Strategy
    lap_times: np.ndarray  # index = tour (0 inutilisé)
    end_times: np.ndarray
    position: int
    positions: np.ndarray = field(repr=False)

    @property
    def finish_time(self) -> float:
        return float(self.end_times[-1])


# --------------------------------------------------------------------------- préparation


def prepare_race(laps: pd.DataFrame, model: LapTimeModel, pit_loss: float, driver: str) -> RaceContext:
    n_laps = total_laps(laps)
    table = laps.pivot_table(index="LapNumber", columns="Driver", values="RaceTimeS", aggfunc="first")
    table = table.reindex(range(n_laps + 1))
    if driver not in table:
        raise ValueError(f"Pilote {driver} absent de la course.")
    check_supported(laps, driver, model)
    own = laps[laps["Driver"] == driver].sort_values("LapNumber")
    first_age = own["TyreLife"].dropna()
    ctx = RaceContext(
        driver=driver,
        model=model,
        pit_loss=pit_loss,
        total_laps=n_laps,
        rivals=[d for d in table.columns if d != driver],
        rival_times=table.drop(columns=driver).to_numpy(float),
        driver_lap1_end=float(table.loc[1, driver]),
        start_tyre_age=int(first_age.iloc[0]) if len(first_age) else 1,
        neutral_lap_time=_neutral_lap_times(laps),
        real_strategy=real_strategy(laps, driver),
        real_finish_time=float(table.loc[n_laps, driver]),
    )
    _calibrate(ctx)
    return ctx


def check_supported(laps: pd.DataFrame, driver: str, model: LapTimeModel) -> None:
    """Refuse proprement les cas hors du modèle, au lieu de planter plus loin.

    - Pilote ayant roulé en intermédiaires / pluie : le modèle n'est ajusté que sur
      piste sèche, il ne sait pas prédire ces tours.
    - Pilote ayant utilisé un pneu sec sans assez de tours propres pour le modéliser.
    """
    wet = wet_laps_by_driver(laps).get(driver, 0)
    if wet:
        raise UnsupportedRaceError(
            f"{driver} a roulé {wet} tours en intermédiaires ou pneus pluie. Le simulateur ne gère "
            "pour l'instant que les stratégies sur piste sèche."
        )
    for compound in real_strategy(laps, driver).compounds:
        if compound not in model.deg:
            raise UnsupportedRaceError(
                f"Pas assez de tours propres en {compound.lower()} dans cette course pour modéliser ce pneu."
            )


def _neutral_lap_times(laps: pd.DataFrame) -> dict[int, float]:
    neutral = laps[laps["TrackStatus"].map(lambda s: bool(set(str(s)) & NEUTRALISED))]
    medians = neutral.groupby("LapNumber")["LapTimeS"].median().dropna()
    return {int(lap): float(t) for lap, t in medians.items()}


def _calibrate(ctx: RaceContext) -> None:
    """Ajuste un biais par tour pour que la vraie stratégie redonne le vrai temps final."""
    if np.isnan(ctx.real_finish_time):
        return  # pilote non classé : pas de référence
    modelled_laps = ctx.total_laps - 1 - len(ctx.neutral_lap_time)
    for _ in range(CALIBRATION_ROUNDS):
        error = ctx.real_finish_time - simulate(ctx, ctx.real_strategy).finish_time
        ctx.calibration += error / max(modelled_laps, 1)


# --------------------------------------------------------------------------- simulation


def simulate(ctx: RaceContext, strategy: Strategy) -> SimResult:
    n = ctx.total_laps
    lap_times = np.full(n + 1, np.nan)
    end_times = np.full(n + 1, np.nan)
    end_times[1] = ctx.driver_lap1_end
    for lap in range(2, n + 1):
        lap_times[lap] = _lap_time(ctx, strategy, lap)
        tentative = end_times[lap - 1] + lap_times[lap]
        end_times[lap] = _resolve_traffic(ctx, lap, end_times[lap - 1], tentative)
        lap_times[lap] = end_times[lap] - end_times[lap - 1]
    positions = _positions(ctx, end_times)
    return SimResult(strategy, lap_times, end_times, int(positions[-1]), positions)


def _lap_time(ctx: RaceContext, strategy: Strategy, lap: int) -> float:
    neutral = lap in ctx.neutral_lap_time
    if neutral:
        t = ctx.neutral_lap_time[lap]
    else:
        compound = strategy.compound_on_lap(lap)
        t = float(ctx.model.predict(ctx.driver, compound, _tyre_age(ctx, strategy, lap), lap)) + ctx.calibration
    if lap in strategy.pit_laps:
        t += ctx.pit_loss * (SC_PIT_LOSS_FACTOR if neutral else 1.0)
    return t


def _tyre_age(ctx: RaceContext, strategy: Strategy, lap: int) -> int:
    previous_stops = [p for p in strategy.pit_laps if p < lap]
    if not previous_stops:
        return ctx.start_tyre_age + lap - 1
    return lap - previous_stops[-1]


def _resolve_traffic(ctx: RaceContext, lap: int, prev_end: float, tentative: float) -> float:
    """Applique les dépassements : on ne passe la voiture devant que si on est assez rapide."""
    before, after = ctx.rival_times[lap - 1], ctx.rival_times[lap]
    ahead = (before < prev_end) & ~np.isnan(after)
    neutral = lap in ctx.neutral_lap_time
    for idx in np.argsort(-np.where(ahead, after, -np.inf)):  # la plus proche d'abord
        if not ahead[idx] or tentative >= after[idx] + FOLLOW_GAP_S:
            break
        rival_lap = after[idx] - before[idx]
        our_lap = tentative - prev_end
        if not neutral and rival_lap - our_lap >= OVERTAKE_DELTA_S:
            continue  # dépassement réussi, on regarde la voiture suivante
        return after[idx] + FOLLOW_GAP_S
    return tentative


def _positions(ctx: RaceContext, end_times: np.ndarray) -> np.ndarray:
    """Position à chaque tour : 1 + nombre de rivaux passés plus tôt sur la ligne."""
    with np.errstate(invalid="ignore"):
        ahead = ctx.rival_times < end_times[:, None]
    return 1 + ahead.sum(axis=1)
