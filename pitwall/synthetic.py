"""Course factice au format FastF1, pour tester le code sans connexion.

Les paramètres « vrais » sont connus, ce qui permet de vérifier que
l'ajustement les retrouve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import start_phase

TRUE_PARAMS = {
    "base": 81.0,
    "fuel_s_per_lap": 0.055,
    "compound_offset": {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.45},
    "deg": {"SOFT": 0.085, "MEDIUM": 0.045, "HARD": 0.025},
    "pit_loss": 22.5,
    "start_penalty": 0.8,
}

GRID_GAP_S = 0.4  # écart sur la grille entre deux voitures consécutives

STRATEGIES = [
    [("MEDIUM", 20), ("HARD", None)],
    [("SOFT", 14), ("HARD", None)],
    [("HARD", 30), ("MEDIUM", None)],
    [("MEDIUM", 16), ("HARD", 22), ("SOFT", None)],
    [("SOFT", 12), ("MEDIUM", 18), ("MEDIUM", None)],
]


def make_race(n_drivers: int = 16, total_laps: int = 53, seed: int = 0, sc_laps=(31, 32, 33)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    P = TRUE_PARAMS
    rows = []
    for i in range(n_drivers):
        drv = f"D{i:02d}"
        pace = rng.normal(0, 0.35)
        strat = STRATEGIES[i % len(STRATEGIES)]
        stints, left = [], total_laps
        for c, n in strat:
            n = left if n is None else n + int(rng.integers(-2, 3))
            stints.append((c, n))
            left -= n
        lap, elapsed = 0, GRID_GAP_S * i
        for s_idx, (c, n) in enumerate(stints, start=1):
            for age in range(1, n + 1):
                lap += 1
                t = (
                    P["base"]
                    + pace
                    + P["fuel_s_per_lap"] * (total_laps - lap)
                    + P["compound_offset"][c]
                    + P["deg"][c] * age
                    + P["start_penalty"] * float(start_phase(lap))
                    + rng.normal(0, 0.18)
                )
                if rng.random() < 0.05:  # trafic
                    t += rng.uniform(0.5, 2.5)
                status = "4" if lap in sc_laps else "1"
                if status == "4":
                    t += 25
                pit_in = age == n and lap != total_laps
                pit_out = age == 1 and s_idx > 1
                if pit_in:
                    t += P["pit_loss"] * 0.45
                if pit_out:
                    t += P["pit_loss"] * 0.55
                if lap == 1:
                    t += 6
                elapsed += t
                rows.append(
                    {
                        "Driver": drv,
                        "LapNumber": float(lap),
                        "LapTime": pd.Timedelta(seconds=t),
                        "LapTimeS": t,
                        "RaceTimeS": elapsed,
                        "Compound": c,
                        "TyreLife": float(age),
                        "Stint": float(s_idx),
                        "PitInTime": pd.Timedelta(seconds=1) if pit_in else pd.NaT,
                        "PitOutTime": pd.Timedelta(seconds=1) if (pit_out or lap == 1) else pd.NaT,
                        "TrackStatus": status,
                        "Deleted": False,
                    }
                )
    return pd.DataFrame(rows)
