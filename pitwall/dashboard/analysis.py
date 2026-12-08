"""Calculs du tableau de bord, sans aucune dépendance à Streamlit (testables seuls)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..fit import RaceFit, fit_race
from ..optimize import best_strategies, undercut_scan
from ..simulate import RaceContext, SimResult, prepare_race, simulate
from ..strategy import MAX_STOPS, Strategy


@dataclass
class Analysis:
    fit: RaceFit
    ctx: RaceContext
    real: SimResult
    best: SimResult
    ranking: pd.DataFrame

    @property
    def driver(self) -> str:
        return self.ctx.driver

    @property
    def time_gain(self) -> float:
        """Secondes gagnées par la meilleure stratégie (négatif = plus rapide)."""
        return self.best.finish_time - self.real.finish_time

    @property
    def places_gained(self) -> int:
        return self.real.position - self.best.position


def drivers_by_finish(laps: pd.DataFrame) -> list[str]:
    """Pilotes dans l'ordre d'arrivée réel (les non-classés à la fin)."""
    last = laps.sort_values("LapNumber").groupby("Driver").tail(1)
    order = last.sort_values(["LapNumber", "RaceTimeS"], ascending=[False, True])
    return list(order["Driver"])


def analyse(laps: pd.DataFrame, driver: str, max_stops: int = MAX_STOPS, lap_step: int = 1, top: int = 10) -> Analysis:
    fit = fit_race(laps)
    ctx = prepare_race(laps, fit.model, fit.pit_loss["median"], driver)
    ranking = best_strategies(ctx, max_stops=max_stops, lap_step=lap_step, top=top)
    best_strategy: Strategy = ranking.loc[0, "strategy"]
    return Analysis(
        fit=fit,
        ctx=ctx,
        real=simulate(ctx, ctx.real_strategy),
        best=simulate(ctx, best_strategy),
        ranking=ranking,
    )


def undercut(analysis: Analysis, laps: pd.DataFrame, rival: str) -> pd.DataFrame:
    return undercut_scan(analysis.ctx, laps, rival)


def stints(strategy: Strategy, total_laps: int) -> list[tuple[str, int, int]]:
    """(pneu, premier tour, dernier tour) de chaque relais."""
    bounds = (0, *strategy.pit_laps, total_laps)
    return [(c, a + 1, b) for c, a, b in zip(strategy.compounds, bounds, bounds[1:], strict=False)]
