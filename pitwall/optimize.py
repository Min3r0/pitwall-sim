"""Recherche de la meilleure stratégie et scénarios d'undercut."""

from __future__ import annotations

import pandas as pd

from .simulate import RaceContext, SimResult, simulate
from .strategy import MAX_STOPS, Strategy, generate_strategies, real_strategy

UNDERCUT_WINDOW = 6  # tours testés avant et après l'arrêt réel du rival
GAP_CHECK_LAPS_AFTER_STOP = 2  # écart mesuré 2 tours après le dernier des deux arrêts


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
    """Avance ou retarde le 1er arrêt du pilote autour de l'arrêt réel d'un rival.

    Écart > 0 : le pilote est devant le rival deux tours après que les deux se
    sont arrêtés. Undercut = s'arrêter avant le rival ; overcut = s'arrêter après.
    """
    if rival not in ctx.rivals:
        raise ValueError(f"Rival {rival} absent de la course.")
    rival_stop = real_strategy(laps, rival).pit_laps
    if not rival_stop:
        raise ValueError(f"{rival} ne s'est pas arrêté : pas d'undercut possible.")
    rival_lap = rival_stop[0]
    rival_times = ctx.rival_times[:, ctx.rivals.index(rival)]

    base = ctx.real_strategy
    rows = []
    for pit_lap in range(rival_lap - window, rival_lap + window + 1):
        strategy = _with_first_stop(base, pit_lap)
        if strategy is None or not strategy.is_legal(ctx.total_laps, min_stint=1):
            continue
        result = simulate(ctx, strategy)
        check_lap = min(max(pit_lap, rival_lap) + GAP_CHECK_LAPS_AFTER_STOP, ctx.total_laps)
        rows.append(
            {
                "Arrêt au tour": pit_lap,
                "Tours vs rival": pit_lap - rival_lap,
                "Écart sur le rival (s)": round(rival_times[check_lap] - result.end_times[check_lap], 2),
                "Place finale": result.position,
                "Temps (s)": round(result.finish_time, 2),
            }
        )
    return pd.DataFrame(rows)


def _with_first_stop(strategy: Strategy, pit_lap: int) -> Strategy | None:
    if not strategy.pit_laps:
        return None
    later = tuple(p for p in strategy.pit_laps[1:] if p > pit_lap)
    if len(later) != len(strategy.pit_laps) - 1:
        return None
    return Strategy(strategy.compounds, (pit_lap, *later))
