"""Recherche de la meilleure stratégie et scénarios d'undercut."""

from __future__ import annotations

import pandas as pd

from .simulate import RaceContext, SimResult, simulate
from .strategy import MAX_STOPS, Strategy, generate_strategies, real_strategy

UNDERCUT_WINDOW = 4  # marge (tours) autour des vrais arrêts du pilote et du rival


def evaluate(ctx: RaceContext, strategies) -> pd.DataFrame:
    """Simule chaque stratégie ; tri par place à l'arrivée puis par temps."""
    real = simulate(ctx, ctx.real_strategy)
    rows = [_row(simulate(ctx, s), real) for s in strategies]
    return pd.DataFrame(rows).sort_values(["Place", "Temps (s)"]).reset_index(drop=True)


def best_strategies(ctx: RaceContext, max_stops: int = MAX_STOPS, lap_step: int = 1, top: int = 10) -> pd.DataFrame:
    compounds = tuple(ctx.model.compounds)
    candidates = generate_strategies(ctx.total_laps, compounds, max_stops=max_stops, lap_step=lap_step)
    return evaluate(ctx, candidates).head(top)


def _row(result: SimResult, real: SimResult) -> dict:
    return {
        "Stratégie": result.strategy.label(),
        "Arrêts": result.strategy.stops,
        "Place": result.position,
        "Temps (s)": round(result.finish_time, 2),
        "vs réelle (s)": round(result.finish_time - real.finish_time, 2),
        "strategy": result.strategy,
    }


def undercut_scan(ctx: RaceContext, laps: pd.DataFrame, rival: str, window: int = UNDERCUT_WINDOW) -> pd.DataFrame:
    """Déplace le 1er arrêt du pilote et mesure l'effet sur un rival.

    Les tours testés couvrent le vrai arrêt du pilote ET celui du rival, avec
    `window` tours de marge de chaque côté. Pour chaque tour d'arrêt :
        - Situation : undercut (arrêt avant le rival), overcut (après) ou même tour ;
        - Écart au rival à l'arrivée : > 0 = le pilote finit devant le rival.
    Toutes les lignes sont mesurées au même endroit (l'arrivée), donc comparables.
    """
    if rival not in ctx.rivals:
        raise ValueError(f"Rival {rival} absent de la course.")
    if not ctx.real_strategy.pit_laps:
        raise ValueError(f"{ctx.driver} ne s'est pas arrêté : rien à déplacer.")
    rival_stops = real_strategy(laps, rival).pit_laps
    if not rival_stops:
        raise ValueError(f"{rival} ne s'est pas arrêté : pas d'undercut possible.")

    own_lap, rival_lap = ctx.real_strategy.pit_laps[0], rival_stops[0]
    rival_finish = ctx.rival_times[-1, ctx.rivals.index(rival)]
    first, last = min(own_lap, rival_lap) - window, max(own_lap, rival_lap) + window

    rows = []
    for pit_lap in range(first, last + 1):
        strategy = _with_first_stop(ctx.real_strategy, pit_lap)
        if strategy is None or not strategy.is_legal(ctx.total_laps, min_stint=1):
            continue
        result = simulate(ctx, strategy)
        gap = rival_finish - result.finish_time
        rows.append(
            {
                "Arrêt au tour": pit_lap,
                "Situation": _situation(pit_lap, rival_lap),
                "Réel": "←" if pit_lap == own_lap else "",
                "Écart au rival à l'arrivée (s)": round(gap, 2),
                "Devant le rival": "oui" if gap > 0 else "non",
                "Place finale": result.position,
                "Temps (s)": round(result.finish_time, 2),
            }
        )
    return pd.DataFrame(rows)


def _situation(pit_lap: int, rival_lap: int) -> str:
    delta = pit_lap - rival_lap
    if delta < 0:
        return f"undercut ({-delta} t. avant)"
    if delta > 0:
        return f"overcut ({delta} t. après)"
    return "même tour"


def _with_first_stop(strategy: Strategy, pit_lap: int) -> Strategy | None:
    if not strategy.pit_laps:
        return None
    later = tuple(p for p in strategy.pit_laps[1:] if p > pit_lap)
    if len(later) != len(strategy.pit_laps) - 1:
        return None
    return Strategy(strategy.compounds, (pit_lap, *later))
