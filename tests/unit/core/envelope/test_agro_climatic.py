"""GAEZ v4's agro-climatic constraints (fc3): wetness and frost losses by crop type.

The worked examples are GAEZ v4's own (Model Documentation, Ch. 5, Tables 5-2
and 5-3: a grid cell near Ilonga, Tanzania); their rows are quoted from the
documentation. Other tables here are made up.
"""

import csv

import numpy as np
import pytest

from groundshift.core.envelope.agro_climatic import (
    FROST_POINTS,
    WETNESS_POINTS,
    ConstraintTables,
    Losses,
    Wetness,
    equivalent_lgp,
    fc3,
    growing_period_days,
    measure,
    wetness_indicator,
    with_input_level,
)

_WET_BINS = ["0", "1-29", "30-59", "60-89", "90-119", "120-149", "150-179", "180-209",
             "210-239", "240-269", "270-299", "300-329", "330-364", "365-", "365+"]  # fmt: skip
_FROST_BINS = _WET_BINS[:12] + ["330-365"]


def _row(*values):
    """15 values: the documentation's twelve columns (60-89 ... 365+), the first
    repeated for the three shorter classes it leaves out, '365' as both 365- and 365+."""
    *head, last365, plus = values
    return np.array([head[0]] * 3 + head + [last365, plus], dtype=float)


# Table 5-3: 105-day rain-fed grain maize (lowland cultivars).
_MAIZE_LOW = np.stack([
    _row(25, 25, 25, 0, 0, 25, 25, 25, 25, 25, 25, 50),  # b
    _row(50, 25, 0, 0, 0, 0, 0, 0, 0, 25, 25, 50),  # c
    _row(0, 0, 0, 0, 0, 0, 10, 10, 10, 30, 30, 30),  # d
])  # fmt: skip
_MAIZE_HIGH = np.stack([
    _row(0, 0, 0, 0, 0, 0, 25, 25, 25, 25, 25, 25),
    _row(50, 25, 0, 0, 0, 0, 0, 0, 0, 25, 25, 50),
    _row(0, 0, 0, 0, 0, 10, 30, 30, 30, 30, 30, 30),
])  # fmt: skip
# Table 5-2: 150-day rain-fed cotton (tropical cultivars).
_COTTON_LOW = np.stack([
    _row(0, 25, 25, 25, 25, 25, 25, 25, 50, 50, 50, 50),
    _row(0, 25, 25, 25, 25, 25, 25, 50, 50, 50, 50, 50),
    _row(0, 0, 0, 0, 0, 0, 0, 10, 10, 30, 30, 30),
])  # fmt: skip
_COTTON_HIGH = np.stack([
    _row(0, 0, 0, 0, 0, 25, 25, 25, 25, 50, 50, 50),
    _row(0, 0, 0, 0, 0, 25, 25, 50, 50, 50, 50, 50),
    _row(0, 0, 0, 0, 0, 0, 10, 10, 30, 30, 30, 30),
])  # fmt: skip


def _ilonga(**kw):
    # 24.3 °C mean annual temperature, frost free all year, LGPagc 210 days.
    values = dict(lgp_agc=210.0, per_humid=False, annual_mean_c=24.3, frost_free_days=365.0)
    values.update(kw)
    return Wetness(**{k: np.atleast_1d(np.asarray(v)) for k, v in values.items()})


# --- The wetness indicator (GAEZ v4 Ch. 3 and Ch. 5) ---------------------------


def test_growing_period_days_are_warm_days_with_enough_water():
    ta = np.array([[4.0, 6.0, 6.0, 6.0]])
    eta = np.array([[5.0, 2.0, 1.9, 0.0]])
    etm = np.array([[5.0, 5.0, 5.0, 0.0]])
    # Day 1 too cold; day 2 at 40% of ETm counts; day 3 at 38% does not; day 4
    # needs nothing and is warm.
    assert growing_period_days(ta, eta, etm).tolist() == [2]


def test_equivalent_lgp_follows_gaez_curve_and_matches_its_example():
    # Ilonga: 882 mm of rain, 1449 mm of ET0: "Equivalent LGP = 170 days".
    assert np.round(equivalent_lgp(np.array([882 / 1449]))).tolist() == [170.0]
    assert equivalent_lgp(np.array([2.4, 3.0])).tolist() == [366.0, 366.0]
    # The quadratic meets 366 where the curve ends.
    assert equivalent_lgp(np.array([2.3999])) == pytest.approx([366.0], abs=0.05)


@pytest.mark.parametrize(
    ("lgp", "lgp_eq", "agc"),
    [
        (235, 170, 210),  # Ilonga: "we obtain LGPagc = 210 days"
        (300, 400, 300),
        (100, 150, 120),
        (100, 90, 100),
        (150, 999, 150),
    ],
)
def test_the_wetness_indicator_combines_lgp_and_its_equivalent(lgp, lgp_eq, agc):
    assert wetness_indicator(np.array([lgp]), np.array([lgp_eq])).tolist() == [agc]


def test_a_cells_wetness_is_measured_on_its_weather_and_reference_balance():
    from groundshift.core.envelope.crop_water import SoilWater
    from groundshift.core.envelope.daily import DailyWeather

    rows = lambda *v: np.repeat(np.array(v, dtype=float)[:, None], 365, axis=1)  # noqa: E731
    # Wet and warm all year; dry and warm; wet but cold.
    weather = DailyWeather(
        ta=rows(25.0, 25.0, 3.0), tx=rows(30.0, 30.0, 6.0),
        pr=rows(10.0, 0.0, 10.0), et0=rows(4.0, 4.0, 1.0),
    )  # fmt: skip
    w = measure(weather, SoilWater(100.0, 0.55).reference(weather))
    # P/ET0 2.5 gives an equivalent LGP of 366; with no rain, 14 days.
    assert w.lgp_agc.tolist() == [365.0, 14.0, 120.0]
    assert w.per_humid.tolist() == [True, False, False]
    assert w.annual_mean_c.tolist() == pytest.approx([25.0, 25.0, 3.0])
    assert w.frost_free_days.tolist() == [365.0, 365.0, 0.0]


# --- fc3 -----------------------------------------------------------------------


def test_gaez_worked_example_maize():
    # "fc3 = 0.875 x 1.0 x 1.0 = 0.875" at low inputs; "1.0 x 1.0 x 0.95" at high.
    low = Losses(warm=_MAIZE_LOW, cold=_MAIZE_LOW, frost=None)
    high = Losses(warm=_MAIZE_HIGH, cold=_MAIZE_HIGH, frost=None)
    assert fc3(low, _ilonga()).tolist() == pytest.approx([0.875])
    assert fc3(high, _ilonga()).tolist() == pytest.approx([0.95])


def test_gaez_worked_example_cotton():
    # "fc3 = 0.75 x 0.75 x 1.0 = 0.5625"; high inputs "0.875 x 0.875 x 1.0 = 0.7656".
    low = Losses(warm=_COTTON_LOW, cold=_COTTON_LOW, frost=None)
    high = Losses(warm=_COTTON_HIGH, cold=_COTTON_HIGH, frost=None)
    assert fc3(low, _ilonga()).tolist() == pytest.approx([0.5625])
    assert fc3(high, _ilonga()).tolist() == pytest.approx([0.765625])


def _flat(b=0.0, c=0.0, d=0.0):
    return np.stack([np.full(15, b), np.full(15, c), np.full(15, d)])


def test_values_sit_at_the_middle_of_their_class_and_are_interpolated_between():
    b = np.zeros(15)
    b[7], b[8] = 20.0, 40.0  # 180-209 at day 195, 210-239 at day 225
    losses = Losses(warm=np.stack([b, b * 0, b * 0]), cold=None, frost=None)
    got = fc3(losses, _ilonga(lgp_agc=[195.0, 205.0, 225.0]))
    assert got.tolist() == pytest.approx([0.8, 1 - 0.2 - 0.2 * 10 / 30, 0.6])


def test_the_wettest_class_is_used_only_where_every_month_is_wet():
    b = np.zeros(15)
    b[13], b[14] = 10.0, 50.0  # 365- and 365+
    losses = Losses(warm=np.stack([b, b * 0, b * 0]), cold=None, frost=None)
    got = fc3(losses, _ilonga(lgp_agc=[365.0, 365.0], per_humid=[False, True]))
    assert got.tolist() == pytest.approx([0.9, 0.5])


def test_between_10_and_20_c_the_losses_are_between_the_cold_and_warm_tables():
    losses = Losses(warm=_flat(b=50.0), cold=_flat(b=10.0), frost=None)
    got = fc3(losses, _ilonga(annual_mean_c=[8.0, 10.0, 15.0, 20.0, 26.0]))
    assert got.tolist() == pytest.approx([0.9, 0.9, 0.7, 0.5, 0.5])


def test_the_three_wetness_losses_multiply():
    losses = Losses(warm=_flat(b=10.0, c=20.0, d=50.0), cold=None, frost=None)
    assert fc3(losses, _ilonga()).tolist() == pytest.approx([0.9 * 0.8 * 0.5])


def test_frost_counts_when_it_is_worse_than_the_wetness_losses_together():
    # GAEZ's frost rows run past 100 and below 0 so that the line between class
    # middles hits its intended values; the loss itself stays within 0-100%.
    frost = np.array([100, 138, -13] + [0] * 10, dtype=float)
    losses = Losses(warm=_flat(b=20.0), cold=None, frost=frost)
    got = fc3(losses, _ilonga(frost_free_days=[15.0, 30.0, 45.0, 365.0]))
    # 15 days: 138 -> 100% lost; 30: halfway, 62.5%; 45: -13 -> none, wetness 0.8.
    assert got.tolist() == pytest.approx([0.0, 0.375, 0.8, 0.8])


def test_points_are_gaez_class_middles():
    assert WETNESS_POINTS.tolist() == [0, *range(15, 346, 30), 365]
    assert FROST_POINTS.tolist() == [0, *range(15, 346, 30)]


# --- The tables (written by scripts/ingest/download_gaez_tables.py) ------------


def _write_tables(directory, wet_rows, frost_rows=()):
    with open(directory / "gaez4_wetness_constraints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regime", "climate", "crop", "cycle", "input", "constraint", *_WET_BINS])
        w.writerows(wet_rows)
    with open(directory / "gaez4_frost_constraints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop", "cycle", "input", "constraint", *_FROST_BINS])
        w.writerows(frost_rows)


def _wet(regime, climate, crop, cycle, inp, ct, v):
    return [regime, climate, crop, cycle, inp, ct, *([str(v)] * 15)]


@pytest.fixture
def tables(tmp_path):
    rows = []
    for regime in ("rainfed", "irrigated"):
        for climate, loss in (("above_20c", 40), ("below_10c", 10)):
            for ct in "abcd":
                v = loss if regime == "rainfed" else ""
                rows.append(
                    _wet(regime, climate, "Maize (tropical lowland cultivars)", "90", "low", ct, v)
                )
                rows.append(
                    _wet(regime, climate, "Maize (tropical lowland cultivars)", "90", "high", ct, 0)
                )
    frost = [["Maize (tropical lowland cultivars)", "90", "all", "e", *([""] * 13)]]
    _write_tables(tmp_path, rows, frost)
    return ConstraintTables.load(tmp_path)


def test_losses_are_read_for_the_crop_cycle_regime_and_inputs(tables):
    losses = tables.losses("Maize (tropical lowland cultivars)", "90", "rainfed", "low")
    assert losses.warm.shape == (3, 15) and losses.cold.shape == (3, 15)
    # b, c and d: 'a' (rainfall variability) is not applied, as GAEZ v4 does not.
    assert losses.warm[:, 0].tolist() == [40, 40, 40]
    assert losses.cold[:, 0].tolist() == [10, 10, 10]


def test_not_applicable_is_no_loss(tables):
    losses = tables.losses("Maize (tropical lowland cultivars)", "90", "irrigated", "low")
    assert np.all(losses.warm == 0) and np.all(losses.cold == 0)
    # Frost is "n.a." for lowland maize: no frost row.
    assert losses.frost is None


def test_a_crop_or_cycle_the_tables_lack_is_refused_by_name(tables):
    with pytest.raises(ValueError, match="Maize .tropical lowland cultivars., 105 days"):
        tables.losses("Maize (tropical lowland cultivars)", "105", "rainfed", "low")
    with pytest.raises(ValueError, match="input level"):
        tables.losses("Maize (tropical lowland cultivars)", "90", "rainfed", "medium")


def test_a_perennials_frost_row_can_have_its_own_cycle(tmp_path):
    # Table A5-1.5 lists cocoa's frost row under 365 days; Tables A5-1.1 to A5-1.4
    # list its wetness rows under its cycle (300 days).
    rows = [
        _wet(regime, climate, "Cocoa (comun)", "300", "low", ct, 25)
        for regime in ("rainfed", "irrigated")
        for climate in ("above_20c", "below_10c")
        for ct in "abcd"
    ]
    frost = [["Cocoa (comun)", "365", "all", "e", *(["50"] + [""] * 12)]]
    _write_tables(tmp_path, rows, frost)
    tables = ConstraintTables.load(tmp_path)
    with pytest.raises(ValueError, match="frost row for Cocoa .comun., 300 days"):
        tables.losses("Cocoa (comun)", "300", "rainfed", "low")
    losses = tables.losses("Cocoa (comun)", "300", "rainfed", "low", frost_cycle="365")
    assert losses.warm[:, 0].tolist() == [25, 25, 25]
    assert losses.frost[0] == 50


def test_a_seasons_frost_cycle_reaches_the_tables(tmp_path):
    from groundshift.core.envelope.agro_climatic import AgroClimatic
    from groundshift.core.envelope.crop_water import SoilWater

    rows = [
        _wet(regime, climate, "Cocoa (comun)", "300", "low", ct, 0)
        for regime in ("rainfed", "irrigated")
        for climate in ("above_20c", "below_10c")
        for ct in "abcd"
    ]
    _write_tables(tmp_path, rows, [["Cocoa (comun)", "365", "all", "e", *([""] * 13)]])
    season = AgroClimatic(
        ConstraintTables.load(tmp_path), "Cocoa (comun)", "rainfed", "low",
        SoilWater(100.0, 0.5), frost_cycle="365",
    )  # fmt: skip
    assert season.losses("300").frost is None


def test_the_caveat_says_hargreaves_can_underrate_wetness_losses(tmp_path):
    # Hargreaves ET0 runs high where it is humid (FAO-56): annual rain over ET0, and
    # with it the wetness indicator, come out low, and so do the losses read by it.
    from groundshift.core.envelope.agro_climatic import AgroClimatic
    from groundshift.core.envelope.crop_water import SoilWater

    _write_tables(tmp_path, [], [])
    agro = AgroClimatic(
        ConstraintTables.load(tmp_path), "Cocoa (comun)", "rainfed", "low", SoilWater(100.0, 0.5)
    )
    caveat = agro.caveat()
    assert "Hargreaves" in caveat
    assert "wetness losses may be underrated where it is humid" in caveat


def test_missing_tables_say_how_to_get_them(tmp_path):
    with pytest.raises(ValueError, match="python scripts/ingest/download_gaez_tables.py"):
        ConstraintTables.load(tmp_path / "nowhere")


# --- The input level a run asks for (GAEZ v4: low, intermediate, high) ----------


def _with_constraints(level="low"):
    return {
        "climate_envelope": {"agro_climatic_constraints": {"method": "gaez", "input_level": level}}
    }


def test_the_input_level_is_set_on_a_copy():
    profile = _with_constraints()
    high = with_input_level(profile, "high")
    assert high["climate_envelope"]["agro_climatic_constraints"]["input_level"] == "high"
    assert profile["climate_envelope"]["agro_climatic_constraints"]["input_level"] == "low"


def test_no_input_level_keeps_the_profiles_own():
    assert with_input_level(_with_constraints("intermediate"), None) == _with_constraints(
        "intermediate"
    )


def test_an_unknown_input_level_is_refused():
    with pytest.raises(ValueError, match="low, intermediate, high"):
        with_input_level(_with_constraints(), "medium")


def test_an_input_level_for_a_profile_without_the_constraints_is_refused():
    # The input level changes nothing else: asking for it there cannot be true.
    with pytest.raises(ValueError, match="agro-climatic constraints"):
        with_input_level({"climate_envelope": {"thresholds": {}}}, "high")
