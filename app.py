"""Pitwall · tableau de bord de stratégie de course.

Lancement :  streamlit run app.py
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from pitwall.analysis import Analysis, analyse, drivers_by_finish, undercut
from pitwall.dashboard import charts, theme
from pitwall.data import wet_laps_by_driver
from pitwall.season import SEASON_LAP_STEP, ResultCache, analyse_season, season_summary
from pitwall.simulate import UnsupportedRaceError
from pitwall.sources import load_race_laps
from pitwall.sources.openf1_source import list_races
from pitwall.strategy import MAX_STOPS
from pitwall.synthetic import make_race

FIRST_OPENF1_SEASON = 2023
SOURCES = {"OpenF1 (gratuit)": "openf1", "FastF1 (compte F1TV)": "fastf1", "Démo (course factice)": "demo"}
DEMO_RACE = "Course factice"
DEMO_SEASON = [f"Course factice {i}" for i in range(1, 7)]

st.set_page_config(page_title="Pitwall · Stratégie F1", page_icon="🏁", layout="wide")
theme.register_plotly_template()
st.markdown(theme.CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- données (en cache)


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def cached_races(year: int) -> list[str]:
    return [r["location"] for r in list_races(year)]


@st.cache_data(show_spinner=False)
def cached_laps(source: str, year: int, gp: str) -> pd.DataFrame:
    if source == "demo":
        return make_race()
    return load_race_laps(year, gp, source=source)


@st.cache_data(show_spinner=False)
def cached_analysis(source: str, year: int, gp: str, driver: str, max_stops: int, lap_step: int) -> Analysis:
    return analyse(cached_laps(source, year, gp), driver, max_stops=max_stops, lap_step=lap_step)


@st.cache_data(show_spinner=False)
def cached_undercut(source: str, year: int, gp: str, driver: str, max_stops: int, lap_step: int, rival: str):
    laps = cached_laps(source, year, gp)
    return undercut(cached_analysis(source, year, gp, driver, max_stops, lap_step), laps, rival)


# --------------------------------------------------------------------------- composants


def card(label: str, value: str, hint: str = "") -> str:
    return (
        f'<div class="pw-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="hint">{hint}</div></div>'
    )


def show(fig, container=st) -> None:
    """Affiche une figure avec notre gabarit (theme=None : pas celui de Streamlit)."""
    container.plotly_chart(fig, use_container_width=True, theme=None)


def sidebar() -> dict:
    with st.sidebar:
        st.markdown("### Pitwall")
        st.caption("Simulateur de stratégie de course")
        labels = list(SOURCES)
        wanted = st.query_params.get("source", "openf1")  # ?source=demo pour ouvrir la démo
        default = next((i for i, lbl in enumerate(labels) if SOURCES[lbl] == wanted), 0)
        source = SOURCES[st.selectbox("Source", labels, index=default)]
        if source == "demo":
            year, gp = 0, DEMO_RACE
        else:
            seasons = list(range(date.today().year, FIRST_OPENF1_SEASON - 1, -1))
            year = st.selectbox("Saison", seasons, index=1 if len(seasons) > 1 else 0)
            gp = st.selectbox("Grand Prix", _races_or_stop(year))
        laps = _laps_or_stop(source, year, gp)
        wet = wet_laps_by_driver(laps)
        driver = st.selectbox(
            "Pilote",
            drivers_by_finish(laps),
            format_func=lambda d: f"{d}  ·  pluie ({wet[d]} t.)" if d in wet else d,
            help="Les pilotes marqués « pluie » ont roulé en intermédiaires : non simulables pour l'instant.",
        )
        with st.expander("Options de recherche"):
            max_stops = st.radio("Arrêts maximum", [1, 2], index=MAX_STOPS - 1, horizontal=True)
            lap_step = st.select_slider("Pas entre deux tours d'arrêt testés", [1, 2, 3], value=1)
        st.caption("Les rivaux refont leur vraie course ; seul le pilote choisi change de stratégie.")
    return dict(source=source, year=year, gp=gp, driver=driver, max_stops=max_stops, lap_step=lap_step, laps=laps)


def _races_or_stop(year: int) -> list[str]:
    try:
        races = cached_races(year)
    except Exception as exc:  # réseau, API indisponible
        st.error(f"Impossible de récupérer le calendrier {year} : {exc}")
        st.stop()
    if not races:
        st.warning(f"Aucune course disponible pour {year}.")
        st.stop()
    return races


def _laps_or_stop(source: str, year: int, gp: str) -> pd.DataFrame:
    try:
        with st.spinner("Chargement de la course…"):
            return cached_laps(source, year, gp)
    except Exception as exc:
        st.error(f"Chargement impossible : {exc}")
        st.stop()


def header(p: dict, a: Analysis) -> None:
    season = "" if p["source"] == "demo" else f"{p['year']} · "
    st.markdown(
        f'<div class="pw-eyebrow">{season}{p["gp"]}</div>'
        f'<div class="pw-title">{a.driver} · stratégie de course</div>'
        f'<div class="pw-sub">Réelle : {a.real.strategy.label()} &nbsp;·&nbsp; '
        f"Optimale : {a.best.strategy.label()}</div>",
        unsafe_allow_html=True,
    )


def kpis(a: Analysis) -> None:
    gained = a.places_gained
    cols = st.columns(4)
    cols[0].markdown(card("Résultat réel", f"P{a.real.position}", a.real.strategy.label()), unsafe_allow_html=True)
    cols[1].markdown(
        card("Meilleur résultat", f"P{a.best.position}", f"+{gained} place(s)" if gained else "même place"),
        unsafe_allow_html=True,
    )
    cols[2].markdown(card("Temps gagné", f"{-a.time_gain:.1f} s", "vs stratégie réelle"), unsafe_allow_html=True)
    cols[3].markdown(
        card("Perte au stand", f"{a.ctx.pit_loss:.1f} s", f"modèle ± {a.fit.model.mae:.2f} s/tour"),
        unsafe_allow_html=True,
    )


def tab_strategy(a: Analysis, laps: pd.DataFrame) -> None:
    real_laps = laps[laps["Driver"] == a.driver].sort_values("LapNumber")
    show(charts.strategy_timeline([("Réelle", a.real), ("Optimale", a.best)], a.ctx.total_laps))
    left, right = st.columns(2)
    show(charts.lap_times(a.real, a.best, real_laps), left)
    show(charts.positions(a.real, a.best), right)
    st.markdown("##### Meilleures stratégies")
    st.dataframe(
        a.ranking.drop(columns="strategy"),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Place": st.column_config.NumberColumn(format="P%d"),
            "Temps (s)": st.column_config.NumberColumn(format="%.2f"),
            "vs réelle (s)": st.column_config.NumberColumn(format="%+.2f"),
        },
    )


def tab_undercut(p: dict, a: Analysis) -> None:
    if not a.real.strategy.pit_laps:
        st.info("Le pilote ne s'est pas arrêté : pas d'undercut à tester.")
        return
    rivals = [d for d in drivers_by_finish(p["laps"]) if d != a.driver]
    default = rivals.index(_car_ahead(a)) if _car_ahead(a) in rivals else 0
    rival = st.selectbox("Rival", rivals, index=default)
    try:
        scan = cached_undercut(p["source"], p["year"], p["gp"], a.driver, p["max_stops"], p["lap_step"], rival)
    except ValueError as exc:
        st.info(str(exc))
        return
    show(charts.undercut_gaps(scan, rival))
    st.dataframe(
        scan,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Place finale": st.column_config.NumberColumn(format="P%d"),
            "Écart au rival à l'arrivée (s)": st.column_config.NumberColumn(format="%+.2f"),
            "Temps (s)": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def _car_ahead(a: Analysis) -> str | None:
    finish = a.ctx.rival_times[-1]
    ahead = [(t, r) for t, r in zip(finish, a.ctx.rivals, strict=True) if t < a.real.finish_time]
    return max(ahead)[1] if ahead else None


def _season_races(p: dict) -> list[str]:
    return DEMO_SEASON if p["source"] == "demo" else cached_races(p["year"])


def _season_loader(p: dict):
    if p["source"] == "demo":
        return lambda year, gp: make_race(seed=DEMO_SEASON.index(gp))
    return lambda year, gp: load_race_laps(year, gp, source=p["source"])


def tab_season(p: dict) -> None:
    driver = p["driver"]
    key = ("season", p["source"], p["year"], driver)
    races = _season_races(p)
    st.markdown(
        f"Meilleure stratégie de **{driver}** sur les **{len(races)} courses** de la saison. "
        "Les courses déjà calculées sont gardées en cache : seule la première analyse est longue."
    )
    if st.button(f"Analyser la saison de {driver}", type="primary"):
        bar = st.progress(0.0, text="Préparation…")
        st.session_state[key] = analyse_season(
            p["year"],
            driver,
            races,
            _season_loader(p),
            source=p["source"],
            lap_step=SEASON_LAP_STEP,
            cache=ResultCache(),
            progress=lambda i, n, gp: bar.progress((i - 1) / n, text=f"{gp} ({i}/{n})"),
        )
        bar.empty()
    table = st.session_state.get(key)
    if table is None:
        return
    s = season_summary(table)
    cols = st.columns(4)
    cols[0].markdown(card("Points réels", str(s["points réels"]), "sur les courses analysées"), unsafe_allow_html=True)
    cols[1].markdown(
        card("Points optimaux", str(s["points optimaux"]), f"+{s['points optimaux'] - s['points réels']} points"),
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        card("Places gagnées", f"+{s['places gagnées']}", f"{s['courses améliorées']} course(s) améliorée(s)"),
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        card("Courses analysées", str(s["courses analysées"]), f"{s['courses ignorées']} ignorée(s) (pluie, absence…)"),
        unsafe_allow_html=True,
    )
    show(charts.season_positions(table))
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Place réelle": st.column_config.NumberColumn(format="P%d"),
            "Meilleure place": st.column_config.NumberColumn(format="P%d"),
            "Temps gagné (s)": st.column_config.NumberColumn(format="%.1f"),
        },
    )


def tab_model(a: Analysis) -> None:
    m = a.fit.model
    cols = st.columns(3)
    cols[0].markdown(
        card("Carburant", f"{m.fuel_s_per_kg:.3f} s/kg", f"{m.fuel_s_per_lap:.3f} s par tour"), unsafe_allow_html=True
    )
    cols[1].markdown(card("Départ", f"+{m.start_penalty:.2f} s", "pénalité au 1er tour"), unsafe_allow_html=True)
    cols[2].markdown(
        card("Précision", f"{m.mae:.2f} s", f"erreur moyenne sur {m.n_laps} tours"), unsafe_allow_html=True
    )
    show(charts.degradation(m))
    st.dataframe(m.summary(), hide_index=True, use_container_width=True)


# --------------------------------------------------------------------------- page


def main() -> None:
    p = sidebar()
    try:
        with st.spinner("Simulation de toutes les stratégies…"):
            a = cached_analysis(p["source"], p["year"], p["gp"], p["driver"], p["max_stops"], p["lap_step"])
    except UnsupportedRaceError as exc:
        st.warning(f"**Course non simulable pour {p['driver']}.** {exc}")
        st.stop()
    except ValueError as exc:
        st.error(f"Analyse impossible pour {p['driver']} : {exc}")
        st.stop()
    header(p, a)
    kpis(a)
    st.write("")
    strategy, under, model, season = st.tabs(["Stratégie", "Undercut", "Modèle", "Saison"])
    with strategy:
        tab_strategy(a, p["laps"])
    with under:
        tab_undercut(p, a)
    with model:
        tab_model(a)
    with season:
        tab_season(p)


main()
