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

from .data import DRY_COMPOUNDS

REF_COMPOUND = "MEDIUM"
FUEL_KG_START = 100.0  # charge max réglementaire, pour convertir en s/kg
ROBUST_SCALE_S = 0.5  # au-delà de cet écart (s), un tour pèse moins dans l'ajustement
REQUIRED_COLUMNS = ["LapTimeS", "Compound", "TyreLife", "LapNumber", "Driver"]

# Début de course : trafic serré, pneus et freins à mettre en température.
# Pénalité qui décroît linéairement jusqu'à zéro au tour START_PHASE_LAPS + 1.
START_PHASE_LAPS = 6

# A priori sur l'écart entre mélanges (s vs medium neuf). Il ne compte que pour
# PRIOR_WEIGHT_LAPS tours : il l'emporte seulement quand un pneu a peu de données.
COMPOUND_PRIOR_OFFSET = {"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.4}
PRIOR_WEIGHT_LAPS = 20.0
MIN_RELIABLE_LAPS = 80  # en dessous, les chiffres d'un pneu sont signalés peu fiables
IRLS_ITERATIONS = 20


@dataclass
class LapTimeModel:
    total_laps: int
    base: float
    fuel_s_per_lap: float
    compound_offset: dict[str, float]
    deg: dict[str, float]
    deg2: dict[str, float]
    driver_offset: dict[str, float]
    start_penalty: float = 0.0
    laps_per_compound: dict[str, int] = field(default_factory=dict)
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
        if compound not in self.deg:
            raise ValueError(f"Pas assez de tours propres en {compound} pour modéliser ce pneu.")
        age = np.asarray(tyre_age, dtype=float)
        return self.compound_offset[compound] + self.deg[compound] * age + self.deg2[compound] * age**2

    def predict(self, driver: str | None, compound: str, tyre_age, lap) -> np.ndarray:
        lap = np.asarray(lap, dtype=float)
        return (
            self.base
            + self.driver_pace(driver)
            + self.fuel_s_per_lap * (self.total_laps - lap)
            + self.start_penalty * start_phase(lap)
            + self.tyre_penalty(compound, tyre_age)
        )

    def is_reliable(self, compound: str) -> bool:
        return self.laps_per_compound.get(compound, 0) >= MIN_RELIABLE_LAPS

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
                    "Tours": self.laps_per_compound.get(c, 0),
                    "Fiable": "oui" if self.is_reliable(c) else "non (peu de tours)",
                    "Écart vs medium (s)": round(self.compound_offset[c], 3),
                    "Dégradation (s/tour)": round(self.deg[c], 4),
                    "Dégradation² (s/tour²)": round(self.deg2[c], 5),
                    "Perte après 10 tours (s)": round(float(self.tyre_penalty(c, 10) - self.tyre_penalty(c, 0)), 3),
                    "Perte après 25 tours (s)": round(float(self.tyre_penalty(c, 25) - self.tyre_penalty(c, 0)), 3),
                }
                for c in self.compounds
            ]
        )


def start_phase(lap) -> np.ndarray:
    """1 au premier tour, puis décroît jusqu'à 0 après START_PHASE_LAPS tours."""
    lap = np.asarray(lap, dtype=float)
    return np.clip((START_PHASE_LAPS + 1 - lap) / START_PHASE_LAPS, 0.0, 1.0)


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

    columns: dict[str, np.ndarray] = {"base": np.ones(len(df)), "start": start_phase(df["LapNumber"])}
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


def _prior_rows(design: _Design) -> tuple[np.ndarray, np.ndarray]:
    """Pseudo-observations qui tirent l'écart de chaque pneu vers l'a priori."""
    rows, targets = [], []
    for c in design.compounds:
        name = f"off:{c}"
        if name in design.names:
            row = np.zeros(len(design.names))
            row[design.names.index(name)] = 1.0
            rows.append(row)
            targets.append(COMPOUND_PRIOR_OFFSET[c] - COMPOUND_PRIOR_OFFSET[design.ref_compound])
    return np.array(rows).reshape(-1, len(design.names)), np.array(targets)


def _robust_solve(design: _Design) -> np.ndarray:
    """Moindres carrés repondérés (Huber) avec a priori sur les écarts de pneus.

    Les tours très éloignés du modèle (trafic, erreur) perdent du poids à chaque
    itération ; les pseudo-observations d'a priori gardent un poids fixe.
    """
    X, y = design.X, design.y
    P, p_target = _prior_rows(design)
    weights = np.ones(len(y))
    beta = np.zeros(X.shape[1])
    for _ in range(IRLS_ITERATIONS):
        sw = np.sqrt(weights)[:, None]
        A = np.vstack([X * sw, P * np.sqrt(PRIOR_WEIGHT_LAPS)])
        b = np.concatenate([y * sw[:, 0], p_target * np.sqrt(PRIOR_WEIGHT_LAPS)])
        beta, *_ = np.linalg.lstsq(A, b, rcond=None)
        residuals = np.abs(X @ beta - y)
        weights = np.minimum(1.0, ROBUST_SCALE_S / np.maximum(residuals, 1e-9))
    return beta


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
    beta = _robust_solve(design)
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
        start_penalty=float(p["start"]),
        laps_per_compound=df["Compound"].value_counts().astype(int).to_dict(),
        residual_std=float(np.std(residuals)),
        mae=float(np.mean(np.abs(residuals))),
        n_laps=len(df),
        extras={"ref_compound": design.ref_compound},
    )
