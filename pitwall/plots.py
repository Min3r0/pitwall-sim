"""Graphiques de contrôle du modèle de temps au tour."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .model import LapTimeModel  # noqa: E402

COMPOUND_COLORS = {"SOFT": "#e8002d", "MEDIUM": "#ffd12e", "HARD": "#9a9a9a"}
MAX_TYRE_AGE = 40


def plot_driver_fit(ax, laps: pd.DataFrame, clean: pd.DataFrame, model: LapTimeModel, driver: str) -> None:
    """Vrais temps au tour d'un pilote, avec la courbe du modèle par-dessus."""
    driver_laps = laps[laps["Driver"] == driver].sort_values("LapNumber")
    driver_clean = clean[clean["Driver"] == driver]

    ax.plot(driver_laps["LapNumber"], driver_laps["LapTimeS"], color="#cccccc", lw=1, label="Tous les tours")
    for compound, group in driver_clean.groupby("Compound"):
        ax.scatter(
            group["LapNumber"],
            group["LapTimeS"],
            s=14,
            color=COMPOUND_COLORS.get(compound, "k"),
            edgecolor="k",
            lw=0.3,
            label=f"Réel {compound.lower()}",
        )
    modelled = driver_laps[driver_laps["Compound"].isin(model.compounds)]
    ax.plot(modelled["LapNumber"], model.predict_frame(modelled), color="k", lw=1.5, label="Modèle")

    low, high = np.nanpercentile(driver_clean["LapTimeS"], [1, 99])
    ax.set_ylim(low - 1, high + 1.5)
    ax.set_xlabel("Tour")
    ax.set_ylabel("Temps au tour (s)")
    ax.set_title(f"{driver} : réel vs modèle")
    ax.legend(fontsize=8)


def plot_degradation(ax, model: LapTimeModel) -> None:
    """Pénalité de chaque mélange selon son âge, effet carburant retiré."""
    ages = np.arange(1, MAX_TYRE_AGE + 1)
    for compound in model.compounds:
        penalty = model.tyre_penalty(compound, ages)
        ax.plot(ages, penalty, color=COMPOUND_COLORS[compound], lw=2.5, label=compound.lower())
    ax.set_xlabel("Âge du pneu (tours)")
    ax.set_ylabel("Écart vs medium neuf (s)")
    ax.set_title("Dégradation par mélange (effet carburant retiré)")
    ax.legend()


def save_control_figure(
    laps: pd.DataFrame, clean: pd.DataFrame, model: LapTimeModel, driver: str, title: str, out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5))
    plot_driver_fit(left, laps, clean, model, driver)
    plot_degradation(right, model)
    fig.suptitle(title)
    fig.tight_layout()
    path = out_dir / f"controle_{title.replace(' ', '_')}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
