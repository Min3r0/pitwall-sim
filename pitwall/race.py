"""Étape 2 en ligne de commande : meilleure stratégie et undercut pour un pilote.

Exemples :
    python -m pitwall.race --year 2025 --gp Monza --driver LEC
    python -m pitwall.race --year 2025 --gp Monza --driver LEC --rival NOR
    python -m pitwall.race --demo --driver D05
"""

from __future__ import annotations

import argparse

import pandas as pd

from .fit import fit_race, load_laps
from .optimize import best_strategies, undercut_scan
from .simulate import prepare_race, simulate
from .sources import DEFAULT_SOURCE, SOURCES
from .strategy import MAX_STOPS


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--gp", default="Monza")
    ap.add_argument("--source", choices=SOURCES, default=DEFAULT_SOURCE)
    ap.add_argument("--driver", required=True, help="Code pilote (LEC, VER...)")
    ap.add_argument("--rival", default=None, help="Rival pour l'undercut (par défaut : la voiture devant)")
    ap.add_argument("--max-stops", type=int, default=MAX_STOPS)
    ap.add_argument("--lap-step", type=int, default=1, help="Ne tester qu'un tour d'arrêt sur N (plus rapide)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--demo", action="store_true")
    return ap.parse_args(argv)


def car_ahead(ctx, result) -> str | None:
    """Rival classé juste devant à l'arrivée de la vraie course."""
    finish = ctx.rival_times[-1]
    ahead = [(t, r) for t, r in zip(finish, ctx.rivals, strict=True) if t < result.finish_time]
    return max(ahead)[1] if ahead else None


def main(argv=None) -> None:
    args = parse_args(argv)
    laps, title = load_laps(args)
    fit = fit_race(laps)
    ctx = prepare_race(laps, fit.model, fit.pit_loss["median"], args.driver)
    real = simulate(ctx, ctx.real_strategy)

    print(f"\n=== {title} · {args.driver} ===")
    print(f"Stratégie réelle : {ctx.real_strategy.label()}  →  P{real.position}")
    print(f"Calibration du modèle : {ctx.calibration:+.3f} s/tour")
    with pd.option_context("display.width", 140):
        best = best_strategies(ctx, max_stops=args.max_stops, lap_step=args.lap_step, top=args.top)
        print("\nMeilleures stratégies :")
        print(best.drop(columns="strategy").to_string(index=False))

        rival = args.rival or car_ahead(ctx, real)
        if rival and ctx.real_strategy.stops:
            print(f"\nUndercut / overcut sur {rival} (← = vrai tour d'arrêt, écart > 0 = devant {rival}) :")
            print(undercut_scan(ctx, laps, rival).to_string(index=False))


if __name__ == "__main__":
    main()
