"""Modèle de temps au tour : carburant + dégradation des pneus + rythme du pilote.

    temps(tour) = base
                + rythme_pilote
                + carburant * (tours_restants)          # la voiture s'allège
                + offset_pneu[c]                        # écart de grip entre mélanges
                + deg_pneu[c] * age + deg2_pneu[c] * age²

Les paramètres sont ajustés sur les tours propres d'une vraie course par
moindres carrés robustes (perte soft_l1, peu sensible au trafic restant).
Le carburant et l'usure se distinguent parce que l'âge des pneus revient à
zéro à chaque arrêt alors que la charge de carburant, elle, baisse en continu.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .data import DRY_COMPOUNDS

REF_COMPOUND = "MEDIUM"
FUEL_KG_START = 100.0  # charge max réglementaire, pour convertir en s/kg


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

    # ------------------------------------------------------------------ prédiction
    def predict(self, driver: str | None, compound: str, tyre_age, lap) -> np.ndarray:
        tyre_age = np.asarray(tyre_age, dtype=float)
        lap = np.asarray(lap, dtype=float)
        d = self.driver_offset.get(driver, float(np.median(list(self.driver_offset.values()))))
        return (
            self.base
            + d
            + self.fuel_s_per_lap * (self.total_laps - lap)
            + self.compound_offset[compound]
            + self.deg[compound] * tyre_age
            + self.deg2[compound] * tyre_age**2
        )

    def predict_frame(self, laps: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(laps))
        for i, (drv, c, a, n) in enumerate(
            laps[["Driver", "Compound", "TyreLife", "LapNumber"]].itertuples(index=False)
        ):
            out[i] = self.predict(drv, c, a, n)
        return out

    # ------------------------------------------------------------------ résumé
    @property
    def fuel_s_per_kg(self) -> float:
        return self.fuel_s_per_lap / (FUEL_KG_START / self.total_laps)

    def summary(self) -> pd.DataFrame:
        rows = []
        for c in self.compounds:
            rows.append(
                {
                    "Pneu": c,
                    "Écart vs medium (s)": round(self.compound_offset[c], 3),
                    "Dégradation (s/tour)": round(self.deg[c], 4),
                    "Dégradation² (s/tour²)": round(self.deg2[c], 5),
                    "Perte après 10 tours (s)": round(self.deg[c] * 10 + self.deg2[c] * 100, 3),
                    "Perte après 25 tours (s)": round(self.deg[c] * 25 + self.deg2[c] * 625, 3),
                }
            )
        return pd.DataFrame(rows)

    @property
    def compounds(self) -> list[str]:
        return [c for c in DRY_COMPOUNDS if c in self.deg]


def fit_lap_model(
    clean: pd.DataFrame,
    total_laps: int,
    quadratic: bool = False,
    fuel_s_per_lap: float | None = None,
    f_scale: float = 0.5,
) -> LapTimeModel:
    """Ajuste le modèle sur des tours propres (sortie de `data.clean_laps`).

    quadratic      : ajoute un terme age² par pneu (pour voir une « falaise »).
    fuel_s_per_lap : fixe l'effet carburant au lieu de l'estimer (ex. 0.06).
    """
    df = clean.dropna(subset=["LapTimeS", "Compound", "TyreLife", "LapNumber", "Driver"])
    compounds = [c for c in DRY_COMPOUNDS if c in set(df["Compound"])]
    if not compounds:
        raise ValueError("Aucun tour sur pneus secs à ajuster.")
    ref_c = REF_COMPOUND if REF_COMPOUND in compounds else compounds[0]
    drivers = sorted(df["Driver"].unique())
    ref_d = drivers[0]

    y = df["LapTimeS"].to_numpy(float)
    age = df["TyreLife"].to_numpy(float)
    remaining = total_laps - df["LapNumber"].to_numpy(float)

    cols, names = [np.ones(len(df))], ["base"]
    if fuel_s_per_lap is None:
        cols.append(remaining)
        names.append("fuel")
    else:
        y = y - fuel_s_per_lap * remaining
    for d in drivers:
        if d != ref_d:
            cols.append((df["Driver"] == d).to_numpy(float))
            names.append(f"drv:{d}")
    for c in compounds:
        is_c = (df["Compound"] == c).to_numpy(float)
        if c != ref_c:
            cols.append(is_c)
            names.append(f"off:{c}")
        cols.append(is_c * age)
        names.append(f"deg:{c}")
        if quadratic:
            cols.append(is_c * age**2)
            names.append(f"deg2:{c}")
    X = np.column_stack(cols)

    beta0, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = least_squares(lambda b: X @ b - y, beta0, loss="soft_l1", f_scale=f_scale)
    p = dict(zip(names, res.x))
    resid = X @ res.x - y

    # Recentrer les rythmes pilotes sur la médiane du plateau
    raw = {d: (0.0 if d == ref_d else p[f"drv:{d}"]) for d in drivers}
    med = float(np.median(list(raw.values())))
    driver_offset = {d: v - med for d, v in raw.items()}

    return LapTimeModel(
        total_laps=int(total_laps),
        base=float(p["base"] + med),
        fuel_s_per_lap=float(p["fuel"]) if fuel_s_per_lap is None else float(fuel_s_per_lap),
        compound_offset={c: (0.0 if c == ref_c else float(p[f"off:{c}"])) for c in compounds},
        deg={c: float(p[f"deg:{c}"]) for c in compounds},
        deg2={c: float(p.get(f"deg2:{c}", 0.0)) for c in compounds},
        driver_offset=driver_offset,
        residual_std=float(np.std(resid)),
        mae=float(np.mean(np.abs(resid))),
        n_laps=len(df),
        extras={"ref_compound": ref_c},
    )
