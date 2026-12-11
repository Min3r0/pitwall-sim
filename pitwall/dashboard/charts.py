"""Graphiques Plotly du tableau de bord. Chaque fonction renvoie une figure prête à afficher."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..analysis import stints
from ..model import LapTimeModel
from ..simulate import SimResult
from . import theme

LINE_WIDTH = 2
MARKER_SIZE = 8
MAX_TYRE_AGE = 40
PIT_LAP_MARGIN_S = 1.5  # marge au-dessus des tours normaux, pour ne pas écraser l'échelle


def _base(title: str, x_title: str, y_title: str, height: int = 380) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=theme.TEMPLATE, title=title, height=height)
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title)
    return fig


def lap_times(real: SimResult, best: SimResult, real_laps: pd.DataFrame) -> go.Figure:
    """Vrais temps au tour du pilote vs temps simulés de la meilleure stratégie."""
    fig = _base("Temps au tour", "Tour", "Temps (s)")
    laps = np.arange(len(best.lap_times))
    fig.add_scatter(
        x=real_laps["LapNumber"],
        y=real_laps["LapTimeS"],
        name=f"Réelle · {real.strategy.label()}",
        mode="lines",
        line=dict(color=theme.REAL, width=LINE_WIDTH),
        hovertemplate="%{y:.3f} s<extra>Réelle</extra>",
    )
    fig.add_scatter(
        x=laps[2:],
        y=best.lap_times[2:],
        name=f"Optimale · {best.strategy.label()}",
        mode="lines",
        line=dict(color=theme.OPTIMAL, width=LINE_WIDTH),
        hovertemplate="%{y:.3f} s<extra>Optimale</extra>",
    )
    green = real_laps["LapTimeS"].dropna()
    low, high = np.nanpercentile(green, [2, 85])
    fig.update_yaxes(range=[low - 0.8, high + PIT_LAP_MARGIN_S])
    for strategy, color in ((real.strategy, theme.REAL), (best.strategy, theme.OPTIMAL)):
        for lap in strategy.pit_laps:
            fig.add_vline(x=lap, line=dict(color=color, width=1, dash="dot"))
    return fig


def positions(real: SimResult, best: SimResult) -> go.Figure:
    fig = _base("Position en course", "Tour", "Position")
    laps = np.arange(1, len(best.positions))
    for result, name, color in ((real, "Réelle", theme.REAL), (best, "Optimale", theme.OPTIMAL)):
        fig.add_scatter(
            x=laps,
            y=result.positions[1:],
            name=name,
            mode="lines",
            line=dict(color=color, width=LINE_WIDTH, shape="hv"),
            hovertemplate="P%{y}<extra>" + name + "</extra>",
        )
    fig.update_yaxes(autorange="reversed", dtick=1, tickprefix="P")
    return fig


def strategy_timeline(results: list[tuple[str, SimResult]], total_laps: int) -> go.Figure:
    """Relais de chaque stratégie, en barres horizontales colorées par pneu."""
    fig = _base("Relais", "Tour", "", height=60 + 70 * len(results))
    shown: set[str] = set()
    for name, result in results:
        for compound, first, last in stints(result.strategy, total_laps):
            fig.add_bar(
                y=[name],
                x=[last - first + 1],
                base=[first - 1],
                orientation="h",
                marker=dict(color=theme.COMPOUND[compound], line=dict(color=theme.SURFACE, width=2)),
                name=theme.COMPOUND_LABEL[compound],
                legendgroup=compound,
                showlegend=compound not in shown,
                text=f"{theme.COMPOUND_LABEL[compound]} · {last - first + 1} t.",
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#111111"),
                hovertemplate=f"{theme.COMPOUND_LABEL[compound]} · tours {first}–{last}<extra>{name}</extra>",
            )
            shown.add(compound)
    fig.update_layout(barmode="overlay", hovermode="closest", bargap=0.45)
    fig.update_xaxes(range=[0, total_laps])
    return fig


def undercut_gaps(scan: pd.DataFrame, rival: str) -> go.Figure:
    gap_col = "Écart au rival à l'arrivée (s)"
    fig = _base(f"Écart à l'arrivée sur {rival} selon le tour d'arrêt", "Tour d'arrêt", "Écart (s), + = devant")
    fig.add_hline(y=0, line=dict(color=theme.TEXT_MUTED, width=1))
    fig.add_scatter(
        x=scan["Arrêt au tour"],
        y=scan[gap_col],
        mode="lines+markers",
        name="Écart",
        line=dict(color=theme.OPTIMAL, width=LINE_WIDTH),
        marker=dict(size=MARKER_SIZE),
        customdata=scan[["Situation", "Place finale"]],
        hovertemplate="Arrêt tour %{x} · %{customdata[0]}<br>Écart %{y:+.2f} s · P%{customdata[1]}<extra></extra>",
        showlegend=False,
    )
    real_row = scan[scan["Réel"] == "←"]
    if not real_row.empty:
        fig.add_scatter(
            x=real_row["Arrêt au tour"],
            y=real_row[gap_col],
            mode="markers+text",
            name="Arrêt réel",
            marker=dict(size=MARKER_SIZE + 4, color=theme.REAL, line=dict(color=theme.SURFACE, width=2)),
            text=["arrêt réel"],
            textposition="bottom center",
            textfont=dict(color=theme.TEXT_MUTED),
            hoverinfo="skip",
            showlegend=False,
        )
    fig.update_layout(hovermode="closest")
    return fig


def degradation(model: LapTimeModel) -> go.Figure:
    fig = _base("Dégradation des pneus (carburant retiré)", "Âge du pneu (tours)", "Écart vs medium neuf (s)")
    ages = np.arange(1, MAX_TYRE_AGE + 1)
    for compound in model.compounds:
        penalty = model.tyre_penalty(compound, ages)
        label = theme.COMPOUND_LABEL[compound] + ("" if model.is_reliable(compound) else " (peu de données)")
        fig.add_scatter(
            x=ages,
            y=penalty,
            mode="lines",
            name=label,
            line=dict(color=theme.COMPOUND[compound], width=LINE_WIDTH),
            hovertemplate="%{y:+.2f} s<extra>" + theme.COMPOUND_LABEL[compound] + "</extra>",
        )
    return fig


def season_positions(table: pd.DataFrame) -> go.Figure:
    """Place réelle vs meilleure place, course par course (haltères)."""
    ok = table[table["Statut"] == "ok"]
    fig = _base("Place à l'arrivée, course par course", "", "Position", height=420)
    for _, row in ok.iterrows():
        fig.add_scatter(
            x=[row["Grand Prix"]] * 2,
            y=[row["Place réelle"], row["Meilleure place"]],
            mode="lines",
            line=dict(color=theme.BORDER, width=3),
            hoverinfo="skip",
            showlegend=False,
        )
    for col, name, color in (("Place réelle", "Réelle", theme.REAL), ("Meilleure place", "Optimale", theme.OPTIMAL)):
        fig.add_scatter(
            x=ok["Grand Prix"],
            y=ok[col],
            mode="markers",
            name=name,
            marker=dict(size=MARKER_SIZE + 4, color=color, line=dict(color=theme.SURFACE, width=2)),
            customdata=ok[["Stratégie réelle" if col == "Place réelle" else "Meilleure stratégie"]],
            hovertemplate="%{x} · P%{y}<br>%{customdata[0]}<extra>" + name + "</extra>",
        )
    worst = int(max(ok["Place réelle"].max(), ok["Meilleure place"].max())) if len(ok) else 20
    fig.update_yaxes(range=[worst + 0.5, 0.5], dtick=1, tickprefix="P")
    fig.update_layout(hovermode="closest")
    return fig
