import numpy as np

from pitwall.data import clean_laps, estimate_pit_loss, total_laps
from pitwall.model import COMPOUND_PRIOR_OFFSET, fit_lap_model
from pitwall.synthetic import TRUE_PARAMS, make_race


def _fit(seed=0):
    laps = make_race(seed=seed)
    return laps, fit_lap_model(clean_laps(laps), total_laps(laps))


def test_clean_laps_drops_pit_sc_and_first_lap():
    laps = make_race()
    clean = clean_laps(laps)
    assert (clean["LapNumber"] > 1).all()
    assert clean["PitInTime"].isna().all() and clean["PitOutTime"].isna().all()
    assert (clean["TrackStatus"] == "1").all()


def test_fit_recovers_true_parameters():
    _, m = _fit()
    P = TRUE_PARAMS
    assert abs(m.fuel_s_per_lap - P["fuel_s_per_lap"]) < 0.01
    for c in ("SOFT", "MEDIUM", "HARD"):
        assert abs(m.deg[c] - P["deg"][c]) < 0.01, c
        assert abs(m.compound_offset[c] - P["compound_offset"][c]) < 0.15, c
    assert m.mae < 0.25


def test_pit_loss_estimate():
    laps, _ = _fit()
    pit = estimate_pit_loss(laps)
    assert abs(pit["median"] - TRUE_PARAMS["pit_loss"]) < 1.0


def test_predict_is_vectorised():
    _, m = _fit()
    t = m.predict("D00", "SOFT", np.arange(1, 6), np.arange(10, 15))
    assert t.shape == (5,)
    assert np.all(np.diff(t) < 0.1)  # usure vs carburant : quasi plat pour le soft


def test_predict_frame_matches_predict():
    laps, m = _fit()
    sample = clean_laps(laps).head(50)
    expected = [m.predict(r.Driver, r.Compound, r.TyreLife, r.LapNumber) for r in sample.itertuples()]
    assert np.allclose(m.predict_frame(sample), expected)


def test_summary_has_one_row_per_compound():
    _, m = _fit()
    assert list(m.summary()["Pneu"]) == ["SOFT", "MEDIUM", "HARD"]


def test_start_penalty_recovered():
    _, m = _fit()
    assert abs(m.start_penalty - TRUE_PARAMS["start_penalty"]) < 0.25


def test_scarce_compound_falls_back_to_prior_and_is_flagged():
    laps = make_race()
    clean = clean_laps(laps)
    soft = clean[clean["Compound"] == "SOFT"]
    scarce = clean.drop(soft.index[8:])  # on ne garde que 8 tours en soft
    m = fit_lap_model(scarce, total_laps(laps))
    assert not m.is_reliable("SOFT") and m.is_reliable("HARD")
    assert m.compound_offset["SOFT"] < 0  # le soft reste plus rapide que le medium à neuf
    assert abs(m.compound_offset["SOFT"] - COMPOUND_PRIOR_OFFSET["SOFT"]) < 0.3
