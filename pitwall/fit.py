"""Étape 1 en ligne de commande : charge une course, ajuste le modèle, trace les contrôles.

Exemples :
    python -m pitwall.fit --year 2025 --gp Monza --driver LEC
    python -m pitwall.fit --year 2025 --gp Monza --source fastf1   # compte F1TV requis
    python -m pitwall.fit --demo            # course factice, sans Internet
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data import clean_laps, estimate_pit_loss, total_laps
from .model import START_PHASE_LAPS, LapTimeModel, fit_lap_model
from .plots import save_control_figure
from .sources import DEFAULT_SOURCE, SOURCES, load_race_laps


@dataclass
class RaceFit:
    laps: pd.DataFrame
    clean: pd.DataFrame
    model: LapTimeModel
    pit_loss: dict


def fit_race(laps: pd.DataFrame, quadratic: bool = False, fuel: float | None = None) -> RaceFit:
    clean = clean_laps(laps)
    model = fit_lap_model(clean, total_laps(laps), quadratic=quadratic, fuel_s_per_lap=fuel)
    return RaceFit(laps=laps, clean=clean, model=model, pit_loss=estimate_pit_loss(laps))


def print_report(fit: RaceFit, title: str) -> None:
    m, pit = fit.model, fit.pit_loss
    print(f"\n=== {title} ===")
    print(f"Tours propres utilisés : {m.n_laps} / {fit.laps['LapTimeS'].notna().sum()}")
    print(f"Effet carburant : {m.fuel_s_per_lap:.3f} s par tour de carburant (≈ {m.fuel_s_per_kg:.3f} s/kg)")
    print(f"Pénalité de début de course : {m.start_penalty:+.2f} s au 1er tour, nulle après {START_PHASE_LAPS} tours")
    print(f"Perte au stand (médiane de {len(pit['detail'])} arrêts) : {pit['median']:.1f} s")
    print(f"Erreur moyenne du modèle : {m.mae:.3f} s/tour (écart-type {m.residual_std:.3f} s)")
    print(m.summary().to_string(index=False))


def fastest_driver(model: LapTimeModel) -> str:
    return min(model.driver_offset, key=model.driver_offset.get)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--gp", default="Monza", help="Nom ou numéro de manche")
    ap.add_argument(
        "--source", choices=SOURCES, default=DEFAULT_SOURCE, help="openf1 (gratuit) ou fastf1 (compte F1TV)"
    )
    ap.add_argument("--driver", default=None, help="Code pilote (LEC, VER...)")
    ap.add_argument("--quadratic", action="store_true", help="Dégradation non linéaire (falaise)")
    ap.add_argument("--fuel", type=float, default=None, help="Fixer l'effet carburant (s/tour)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--demo", action="store_true", help="Course factice, sans Internet")
    return ap.parse_args(argv)


def load_laps(args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    if args.demo:
        from .synthetic import make_race

        return make_race(), "Demo"
    gp = int(args.gp) if str(args.gp).isdigit() else args.gp
    return load_race_laps(args.year, gp, source=args.source), f"{args.year} {args.gp}"


def main(argv=None) -> None:
    args = parse_args(argv)
    laps, title = load_laps(args)
    fit = fit_race(laps, quadratic=args.quadratic, fuel=args.fuel)
    print_report(fit, title)
    driver = args.driver or fastest_driver(fit.model)
    path = save_control_figure(laps, fit.clean, fit.model, driver, title, Path(args.out))
    print(f"Graphique : {path}")


if __name__ == "__main__":
    main()
