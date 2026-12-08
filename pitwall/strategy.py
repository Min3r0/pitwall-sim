"""Stratégies de course : suite de relais (pneu) séparés par des tours d'arrêt."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations, product

import pandas as pd

from .data import DRY_COMPOUNDS

MIN_STINT_LAPS = 6
MAX_STOPS = 2
MIN_DRY_COMPOUNDS = 2  # règlement : au moins deux mélanges secs différents en course


@dataclass(frozen=True)
class Strategy:
    compounds: tuple[str, ...]  # un pneu par relais
    pit_laps: tuple[int, ...]  # tour d'entrée aux stands, un de moins que de relais

    def __post_init__(self):
        if len(self.compounds) != len(self.pit_laps) + 1:
            raise ValueError("Il faut exactement un relais de plus que d'arrêts.")
        if list(self.pit_laps) != sorted(set(self.pit_laps)):
            raise ValueError("Les tours d'arrêt doivent être distincts et croissants.")

    @property
    def stops(self) -> int:
        return len(self.pit_laps)

    def compound_on_lap(self, lap: int) -> str:
        return self.compounds[sum(lap > p for p in self.pit_laps)]

    def is_legal(self, total_laps: int, min_stint: int = MIN_STINT_LAPS) -> bool:
        bounds = (0, *self.pit_laps, total_laps)
        stints_ok = all(b - a >= min_stint for a, b in zip(bounds, bounds[1:], strict=False))
        return stints_ok and len(set(self.compounds)) >= MIN_DRY_COMPOUNDS

    def label(self) -> str:
        parts = [self.compounds[0][0]]
        for lap, compound in zip(self.pit_laps, self.compounds[1:], strict=True):
            parts.append(f"{lap}→{compound[0]}")
        return " ".join(parts)


def generate_strategies(
    total_laps: int,
    compounds: tuple[str, ...] = DRY_COMPOUNDS,
    max_stops: int = MAX_STOPS,
    min_stint: int = MIN_STINT_LAPS,
    lap_step: int = 1,
) -> Iterator[Strategy]:
    """Toutes les stratégies légales de 1 à `max_stops` arrêts.

    `lap_step` > 1 n'essaie qu'un tour d'arrêt sur `lap_step` pour aller plus vite.
    """
    candidate_laps = range(min_stint, total_laps - min_stint + 1, lap_step)
    for stops in range(1, max_stops + 1):
        for tyres in product(compounds, repeat=stops + 1):
            if len(set(tyres)) < MIN_DRY_COMPOUNDS:
                continue
            for pit_laps in combinations(candidate_laps, stops):
                strategy = Strategy(tyres, pit_laps)
                if strategy.is_legal(total_laps, min_stint):
                    yield strategy


def real_strategy(laps: pd.DataFrame, driver: str) -> Strategy:
    """Stratégie réellement suivie par un pilote, lue dans les tours (relais et pneus)."""
    own = laps[laps["Driver"] == driver].sort_values("LapNumber")
    if own.empty:
        raise ValueError(f"Pilote {driver} absent de la course.")
    stints = own.dropna(subset=["Stint", "Compound"]).groupby("Stint")
    compounds = tuple(group["Compound"].iloc[0] for _, group in stints)
    pit_laps = tuple(int(group["LapNumber"].max()) for _, group in stints)[:-1]
    return Strategy(compounds, pit_laps)
