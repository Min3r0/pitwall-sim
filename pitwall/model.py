"""Modèle de temps au tour : carburant + dégradation des pneus + rythme du pilote.

    temps(tour) = base
                + rythme_pilote
                + carburant * tours_restants        # la voiture s'allège
                + offset_pneu[c]                    # écart de grip entre mélanges
                + deg_pneu[c] * age + deg2_pneu[c] * age²

Les paramètres sont ajustés sur les tours propres d'une vraie course par
moindres carrés robustes (perte soft_l1, peu sensible au trafic restant).
Le carburant et l'usure se distinguent parce que l'âge des pneus revient à
zéro à chaque arrêt alors que la charge de carburant baisse en continu.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .data import DRY_COMPOUNDS

REF_COMPOUND = "MEDIUM"
FUEL_KG_START = 100.0  # charge max réglementaire, pour convertir en s/kg
ROBUST_SCALE_S = 0.5  # au-delà de cet écart (s), un tour pèse moins dans l'ajustement
REQUIRED_COLUMNS = ["LapTimeS", "Compound", "TyreLife", "LapNumber", "Driver"]


@dataclass
class LapTimeModel:
    total_laps: int
    base: float
    fuel_s_per_lap: float
    compound_offset: dict[str, float]
    deg: dict[str, float]
    deg2: dict[str, float]
    driver_offset: dict[str, float]
    residual_std: float = float("nan")
    mae: float = float("nan")
    n_laps: int = 0
    extras: dict = field(default_factory=dict)

    @property
    def compounds(self) -> list[str]:
        return [c for c in DRY_COMPOUNDS if c in self.deg]

    @property
    def fuel_s_per_kg(self) -> float:
        return self.fuel_s_per_lap / (FUEL_KG_START / self.total_laps)

    def driver_pace(self, driver: str | None) -> float:
        """Écart de rythme du pilote ; un pilote inconnu reçoit le rythme médian (0)."""
        return self.driver_offset.get(driver, 0.0)

    def tyre_penalty(self, compound: str, tyre_age) -> np.ndarray:
        """Écart vs un medium neuf, carburant exclu."""
        age = np.asarray(tyre_age, dtype=float)
        return self.compound_offset[compound] + self.deg[compound] * age + self.deg2[compound] * age**2

    def predict(self, driver: str | None, compound: str, tyre_age, lap) -> np.ndarray:
        remaining = self.total_laps - np.asarray(lap, dtype=float)
        return (
            self.base
            + self.driver_pace(driver)
            + self.fuel_s_per_lap * remaining
            + self.tyre_penalty(compound, tyre_age)
        )

    def predict_frame(self, laps: pd.DataFrame) -> np.ndarray:
        """Prédit chaque ligne d'un DataFrame de tours (colonnes FastF1)."""
        out = np.full(len(laps), np.nan)
        for (driver, compound), idx in laps.groupby(["Driver", "Compound"]).indices.items():
            if compound in self.deg:
                rows = laps.iloc[idx]
                out[idx] = self.predict(driver, compound, rows["TyreLife"], rows["LapNumber"])
        return out

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Pneu": c,
                    "Écart vs medium (s)": round(self.compound_offset[c], 3),
                    "Dégradation (s/tour)": round(self.deg[c], 4),
                    "Dégradation² (s/tour²)": round(self.deg2[c], 5),
                    "Perte après 10 tours (s)": round(float(self.tyre_penalty(c, 10) - self.tyre_penalty(c, 0)), 3),
                    "Perte après 25 tours (s)": round(float(self.tyre_penalty(c, 25) - self.tyre_penalty(c, 0)), 3),
                }
                for c in self.compounds
            ]
        )


@dataclass
class _Design:
    X: np.ndarray
    y: np.ndarray
    names: list[str]
    drivers: list[str]
    compounds: list[str]
    ref_compound: str


def _build_design(df: pd.DataFrame, total_laps: int, quadratic: bool, fixed_fuel: float | None) -> _Design:
    compounds = [c for c in DRY_COMPOUNDS if c in set(df["Compound"])]
    if not compounds:
        raise ValueError("Aucun tour sur pneus secs à ajuster.")
    ref_compound = REF_COMPOUND if REF_COMPOUND in compounds else compounds[0]
    drivers = sorted(df["Driver"].unique())

    y = df["LapTimeS"].to_numpy(float)
    age = df["TyreLife"].to_numpy(float)
    remaining = total_laps - df["LapNumber"].to_numpy(float)

    columns: dict[str, np.ndarray] = {"base": np.ones(len(df))}
    if fixed_fuel is None:
        columns["fuel"] = remaining
    else:
        y = y - fixed_fuel * remaining
    for d in drivers[1:]:  # le premier pilote sert de référence
        columns[f"drv:{d}"] = (df["Driver"] == d).to_numpy(float)
    for c in compounds:
        is_c = (df["Compound"] == c).to_numpy(float)
        if c != ref_compound:
            columns[f"off:{c}"] = is_c
        columns[f"deg:{c}"] = is_c * age
        if quadratic:
            columns[f"deg2:{c}"] = is_c * age**2

    return _Design(
        X=np.column_stack(list(columns.values())),
        y=y,
        names=list(columns),
        drivers=drivers,
        compounds=compounds,
        ref_compound=ref_compound,
    )


def _robust_solve(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    start, *_ = np.linalg.lstsq(X, y, rcond=None)
    return least_squares(lambda b: X @ b - y, start, loss="soft_l1", f_scale=ROBUST_SCALE_S).x


def fit_lap_model(
    clean: pd.DataFrame,
    total_laps: int,
    quadratic: bool = False,
    fuel_s_per_lap: float | None = None,
) -> LapTimeModel:
    """Ajuste le modèle sur des tours propres (sortie de `data.clean_laps`).

    quadratic      : ajoute un terme âge² par pneu (pour voir une « falaise »).
    fuel_s_per_lap : fixe l'effet carburant au lieu de l'estimer (ex. 0.06).
    """
    df = clean.dropna(subset=REQUIRED_COLUMNS)
    design = _build_design(df, total_laps, quadratic, fuel_s_per_lap)
    beta = _robust_solve(design.X, design.y)
    p = dict(zip(design.names, beta, strict=True))
    residuals = design.X @ beta - design.y

    # Rythmes pilotes recentrés sur la médiane du plateau
    raw_pace = {d: p.get(f"drv:{d}", 0.0) for d in design.drivers}
    median_pace = float(np.median(list(raw_pace.values())))

    return LapTimeModel(
        total_laps=int(total_laps),
        base=float(p["base"] + median_pace),
        fuel_s_per_lap=float(p["fuel"] if fuel_s_per_lap is None else fuel_s_per_lap),
        compound_offset={c: float(p.get(f"off:{c}", 0.0)) for c in design.compounds},
        deg={c: float(p[f"deg:{c}"]) for c in design.compounds},
        deg2={c: float(p.get(f"deg2:{c}", 0.0)) for c in design.compounds},
        driver_offset={d: float(v - median_pace) for d, v in raw_pace.items()},
        residual_std=float(np.std(residuals)),
        mae=float(np.mean(np.abs(residuals))),
        n_laps=len(df),
        extras={"ref_compound": design.ref_compound},
    )
