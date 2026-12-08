"""Identité visuelle du tableau de bord : couleurs, gabarit Plotly et CSS."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# Surfaces et encres (thème sombre « mur des stands »)
PAGE_BG = "#111111"
SURFACE = "#191919"
BORDER = "#2a2a2a"
GRID = "#262626"
TEXT = "#efefef"
TEXT_MUTED = "#9c9c9c"

# Séries catégorielles, ordre fixe validé (daltonisme, contraste) sur fond sombre
OPTIMAL = "#338ced"  # stratégie optimale
REAL = "#e76624"  # stratégie réelle
RIVAL = "#00a888"  # rival

# Mélanges : codes couleur officiels des pneus, toujours accompagnés d'un libellé
COMPOUND = {"SOFT": "#e8002d", "MEDIUM": "#ffd12e", "HARD": "#e6e6e6"}
COMPOUND_LABEL = {"SOFT": "Soft", "MEDIUM": "Medium", "HARD": "Hard"}

FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"
TEMPLATE = "pitwall"


def register_plotly_template() -> None:
    pio.templates[TEMPLATE] = go.layout.Template(
        layout=go.Layout(
            font=dict(family=FONT, color=TEXT, size=13),
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            margin=dict(l=56, r=24, t=64, b=48),
            hovermode="x unified",
            hoverlabel=dict(bgcolor="#222222", bordercolor=BORDER, font=dict(family=FONT, color=TEXT)),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=TEXT_MUTED)),
            xaxis=dict(gridcolor=GRID, zeroline=False, linecolor=BORDER, tickfont=dict(color=TEXT_MUTED)),
            yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=BORDER, tickfont=dict(color=TEXT_MUTED)),
            title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left", y=0.97, yanchor="top"),
        )
    )


CSS = f"""
<style>
  #MainMenu, footer, header [data-testid="stToolbar"] {{ visibility: hidden; }}
  .block-container {{ padding-top: 2rem; max-width: 1280px; }}
  html, body, [class*="css"] {{ font-family: {FONT}; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; font-weight: 600; }}
  .pw-eyebrow {{ color: {TEXT_MUTED}; font-size: 0.78rem; letter-spacing: 0.14em;
                 text-transform: uppercase; margin-bottom: 0.2rem; }}
  .pw-title {{ font-size: 2.1rem; font-weight: 650; line-height: 1.15; margin: 0; }}
  .pw-sub {{ color: {TEXT_MUTED}; margin: 0.35rem 0 1.4rem 0; }}
  .pw-card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px;
              padding: 1rem 1.2rem; height: 100%; }}
  .pw-card .label {{ color: {TEXT_MUTED}; font-size: 0.78rem; letter-spacing: 0.08em;
                     text-transform: uppercase; }}
  .pw-card .value {{ font-size: 1.9rem; font-weight: 650; margin-top: 0.25rem;
                     font-variant-numeric: tabular-nums; }}
  .pw-card .hint {{ color: {TEXT_MUTED}; font-size: 0.85rem; margin-top: 0.15rem; }}
  .pw-chip {{ display: inline-block; padding: 0.1rem 0.55rem; border-radius: 999px;
              border: 1px solid {BORDER}; font-size: 0.8rem; color: {TEXT}; margin-right: 0.3rem; }}
  .pw-chip i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%;
                margin-right: 0.35rem; vertical-align: middle; }}
  [data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
  [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; }}
</style>
"""
