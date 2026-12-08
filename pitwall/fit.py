"""Étape 1 en ligne de commande : charge une course, ajuste le modèle, trace les contrôles.

Exemples :
    python -m pitwall.fit --year 2025 --gp Monza --driver LEC
    python -m pitwall.fit --demo            # course factice, sans Internet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import clean_laps, estimate_pit_loss, laps_frame, load_race, total_laps
from .model import fit_lap_model

COLORS = {"SOFT": "#e8002d", "MEDIUM": "#ffd12e", "HARD": "#9a9a9a"}


def run(laps, driver, title, out_dir: Path, quadratic=False, fuel=None):
    n_total = total_laps(laps)
    clean = clean_laps(laps)
    model = fit_lap_model(clean, n_total, quadratic=quadratic, fuel_s_per_lap=fuel)
    pit = estimate_pit_loss(laps)

    print(f"\n=== {title} ===")
    print(f"Tours propres utilisés : {model.n_laps} / {laps['LapTimeS'].notna().sum()}")
    print(f"Effet carburant : {model.fuel_s_per_lap:.3f} s par tour de carburant (≈ {model.fuel_s_per_kg:.3f} s/kg)")
    print(f"Perte au stand (médiane de {len(pit['detail'])} arrêts) : {pit['median']:.1f} s")
    print(f"Erreur moyenne du modèle : {model.mae:.3f} s/tour (écart-type {model.residual_std:.3f} s)")
    print(model.summary().to_string(index=False))

    if driver is None:
        driver = min(model.driver_offset, key=model.driver_offset.get)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 1) Vrais tours du pilote vs modèle
    ax = axes[0]
    d_all = laps[laps["Driver"] == driver].sort_values("LapNumber")
    d_clean = clean[clean["Driver"] == driver]
    ax.plot(d_all["LapNumber"], d_all["LapTimeS"], color="#cccccc", lw=1, label="Tous les tours")
    for c, g in d_clean.groupby("Compound"):
        ax.scatter(g["LapNumber"], g["LapTimeS"], s=14, color=COLORS.get(c, "k"), edgecolor="k", lw=0.3, label=f"Réel {c.lower()}")
    pred = model.predict_frame(d_all.dropna(subset=["Compound", "TyreLife"]).query("Compound in @COLORS.keys()"))
    sub = d_all.dropna(subset=["Compound", "TyreLife"]).query("Compound in @COLORS.keys()")
    ax.plot(sub["LapNumber"], pred, color="k", lw=1.5, label="Modèle")
    lo, hi = np.nanpercentile(d_clean["LapTimeS"], [1, 99])
    ax.set_ylim(lo - 1, hi + 1.5)
    ax.set_xlabel("Tour")
    ax.set_ylabel("Temps au tour (s)")
    ax.set_title(f"{driver} : réel vs modèle")
    ax.legend(fontsize=8)

    # 2) Courbes de dégradation (carburant neutralisé)
    ax = axes[1]
    ages = np.arange(1, 41)
    for c in model.compounds:
        t = model.compound_offset[c] + model.deg[c] * ages + model.deg2[c] * ages**2
        ax.plot(ages, t, color=COLORS[c], lw=2.5, label=c.lower())
    ax.set_xlabel("Âge du pneu (tours)")
    ax.set_ylabel("Écart vs medium neuf (s)")
    ax.set_title("Dégradation par mélange (effet carburant retiré)")
    ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    path = out_dir / f"controle_{title.replace(' ', '_')}.png"
    fig.savefig(path, dpi=120)
    print(f"Graphique : {path}")
    return model, pit, path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--gp", default="Monza", help="Nom ou numéro de manche")
    ap.add_argument("--driver", default=None, help="Code pilote (LEC, VER...)")
    ap.add_argument("--quadratic", action="store_true", help="Dégradation non linéaire (falaise)")
    ap.add_argument("--fuel", type=float, default=None, help="Fixer l'effet carburant (s/tour)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--demo", action="store_true", help="Course factice, sans Internet")
    a = ap.parse_args(argv)

    if a.demo:
        from .synthetic import make_race

        laps, title = make_race(), "Demo"
    else:
        laps, title = laps_frame(load_race(a.year, a.gp)), f"{a.year} {a.gp}"
    run(laps, a.driver, title, Path(a.out), quadratic=a.quadratic, fuel=a.fuel)


if __name__ == "__main__":
    main()
