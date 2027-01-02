"""GAEZ v4's crop water balance: how much of its water need a rain-fed crop meets.

FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en):
- the daily soil water balance and its actual evapotranspiration (Ch. 3,
  "Actual evapotranspiration (ETa)"): ETa = ETm while rain covers the demand
  or the soil holds readily available water beyond Wr = Wx (1 - p); below
  that, ETa = P + (Wb / Wr) ETm; water above Wx is lost;
- the snow balance (Ch. 3) and the reference crop's Kc (Table 3-4);
- Kc by crop stage and the water-stress factor fc2 (Ch. 4, "Water limited
  biomass production and yields"), with wheat's parameters from Table A4-2.1.
The depletion fraction p and its adjustment for demand are FAO-56's (Allen et
al. 1998, Table 22 and its footnote: p = p + 0.04 (5 - ETc), 0.1 to 0.8).
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.crop_water import CropWater, SoilWater, cold_kc, reference_kc
from groundshift.core.envelope.daily import DailyWeather, daily_weather
from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.core.envelope.monthly import MonthlyClimate

# GAEZ v4 Table A4-2.1, "Wheat (winter)" and "Wheat (spring)".
WATER_BALANCE = {
    "method": "gaez",
    "soil_water_mm": 100.0,
    "depletion_fraction": 0.55,
    "crop_types": {
        "winter wheat": {
            "stages_pct": [15, 30, 0, 12, 23, 20],
            "kc": [0.40, 1.15, 0.30],
            "ky": [0.20, 0.20, 0.20, 0.60, 0.50, 0.20],
            "ky_total": 1.05,
        },
        "spring wheat": {
            "stages_pct": [15, 25, 0, 13, 27, 20],
            "kc": [0.30, 1.10, 0.30],
            "ky": [0.20, 0.20, 0.20, 0.65, 0.55, 0.20],
            "ky_total": 1.15,
        },
    },
}


def winter_wheat() -> CropWater:
    return CropWater.from_profile(WATER_BALANCE, "winter wheat")


SOIL = SoilWater(capacity_mm=100.0, depletion=0.55)


def _step(soil, wb, sb=0.0, ta=20.0, tx=25.0, pr=0.0, et0=5.0, kc=1.0):
    arrays = (np.array([v], dtype=float) for v in (wb, sb, ta, tx, pr, et0, kc))
    wb, sb, eta, etm = soil.step(*arrays)
    return float(wb[0]), float(sb[0]), float(eta[0]), float(etm[0])


# --- Parameters ---------------------------------------------------------------


def test_profile_parameters_are_read_as_gaez_gives_them():
    crop = winter_wheat()
    assert crop.stages == pytest.approx((0.15, 0.30, 0.0, 0.12, 0.23, 0.20))
    assert crop.kc == (0.40, 1.15, 0.30)
    assert crop.ky == (0.20, 0.20, 0.20, 0.60, 0.50, 0.20)
    assert crop.ky_total == 1.05
    assert crop.soil == SOIL


def test_an_unknown_crop_type_is_refused_by_name():
    with pytest.raises(ValueError, match="durum wheat"):
        CropWater.from_profile(WATER_BALANCE, "durum wheat")


# --- Kc and crop stages (GAEZ v4 Ch. 4, Figure 4-2) ----------------------------


def test_kc_follows_the_stages_initial_rise_mid_and_late():
    # 100 days of winter wheat: D1 15 days at Kc1, D2 30 days rising to Kc3,
    # D3 35 days at Kc3, D4 20 days falling to Kc5. Each day is read at its middle.
    kc, stage = winter_wheat().calendar(100)
    assert kc[:15] == pytest.approx([0.40] * 15)
    assert kc[15] == pytest.approx(0.40 + 0.5 / 30 * 0.75)
    assert kc[44] == pytest.approx(0.40 + 29.5 / 30 * 0.75)
    assert kc[45:80] == pytest.approx([1.15] * 35)
    assert kc[80] == pytest.approx(1.15 - 0.5 / 20 * 0.85)
    assert kc[99] == pytest.approx(1.15 - 19.5 / 20 * 0.85)
    # Sub-stages D1, D2a, D2b (none for wheat), D3a, D3b, D4.
    assert np.bincount(stage, minlength=6).tolist() == [15, 30, 0, 12, 23, 20]
    assert (np.diff(stage) >= 0).all()


def test_cold_days_take_the_reference_crops_kc():
    # GAEZ v4 Table 3-4: snow (mean and maximum below 0 °C) 0.0, melt days 0.1,
    # 0-5 °C 0.2.
    ta = np.array([-5.0, -1.0, 3.0])
    tx = np.array([-1.0, 2.0, 8.0])
    assert cold_kc(ta, tx).tolist() == [0.0, 0.1, 0.2]


def test_the_reference_crop_needs_full_water_where_every_day_is_warm():
    ta = np.full((1, 365), 22.0)
    assert (reference_kc(ta, ta + 6) == 1.0).all()


def test_after_a_cold_spell_the_reference_kc_rises_from_half_to_one_in_a_month():
    # GAEZ v4 Table 3-4, cases 2 and 3: Kc increases from 0.5 to 1.0 during the
    # first month, then stays at 1.
    ta = np.full((1, 365), 15.0)
    ta[0, :60] = 2.0
    kc = reference_kc(ta, ta + 6)[0]
    assert kc[:60] == pytest.approx([0.2] * 60)
    assert kc[60] == pytest.approx(0.5)
    assert kc[75] == pytest.approx(0.75)
    assert kc[90:] == pytest.approx([1.0] * 275)


# --- The daily balance (GAEZ v4 Ch. 3) -----------------------------------------


def test_rain_that_covers_the_demand_is_used_first():
    wb, _, eta, etm = _step(SOIL, wb=0.0, pr=8.0)
    assert (eta, etm) == (5.0, 5.0)
    assert wb == 3.0


def test_stored_water_is_drawn_down_freely_then_more_slowly():
    # ETm 5 mm, so p = 0.55 and Wr = 45 mm. Above it the crop takes all it
    # needs; below it, ETa = (Wb / Wr) x ETm.
    wb, used = 100.0, []
    for _ in range(14):
        wb, _, eta, _ = _step(SOIL, wb=wb)
        used.append(eta)
    assert used[:12] == pytest.approx([5.0] * 12)
    assert used[12] == pytest.approx(40 / 45 * 5)
    assert used[13] == pytest.approx((40 - 40 / 45 * 5) / 45 * 5)


def test_actual_evapotranspiration_never_exceeds_the_demand():
    # Just above Wr but short of covering the day: GAEZ's formula would give
    # more than ETm here; the demand caps it.
    _, _, eta, etm = _step(SOIL, wb=47.0, pr=1.0)
    assert eta == etm == 5.0


def test_water_beyond_what_the_soil_holds_is_lost():
    wb, *_ = _step(SOIL, wb=90.0, pr=50.0)
    assert wb == 100.0


@pytest.mark.parametrize(
    ("et0", "depletion"),
    [(5.0, 0.55), (1.0, 0.71), (10.0, 0.35), (0.0, 0.75), (20.0, 0.1)],
)
def test_the_depletion_fraction_follows_fao56_for_the_days_demand(et0, depletion):
    # p = 0.55 + 0.04 (5 - ETc), limited to 0.1-0.8, sets Wr = 100 (1 - p):
    # with a day's need to spare above Wr the crop takes it all; at half of Wr,
    # half its need.
    wr = 100.0 * (1 - depletion)
    _, _, eta, etm = _step(SOIL, wb=wr + et0, et0=et0)
    assert eta == pytest.approx(etm)
    _, _, eta, etm = _step(SOIL, wb=wr * 0.5, et0=et0)
    assert eta == pytest.approx(0.5 * etm)


def test_snow_waits_on_the_ground_and_melts_into_the_soil():
    # Precipitation is snow when the maximum is below 0 °C; it melts at 5.5 mm
    # per °C of maximum above 0 (GAEZ v4 Ch. 3).
    wb, sb, *_ = _step(SOIL, wb=0.0, ta=-6.0, tx=-2.0, pr=10.0, et0=0.0, kc=0.0)
    assert (wb, sb) == (0.0, 10.0)
    wb, sb, *_ = _step(SOIL, wb=wb, sb=sb, ta=2.0, tx=1.0, pr=0.0, et0=0.0, kc=0.0)
    assert (wb, sb) == (5.5, 4.5)


# --- The water-stress factor fc2 (GAEZ v4 Ch. 4) -------------------------------


def _sums(ratios, need=100.0):
    etm = np.full((1, 6), need)
    return np.array([ratios]) * etm, etm


def test_an_even_shortfall_is_judged_on_the_whole_season():
    # 20% short in every stage: 1 - 1.05 x 0.2 = 0.79, below any one stage's.
    eta, etm = _sums([0.8] * 6)
    assert winter_wheat().factor(eta, etm)[0] == pytest.approx(0.79)


def test_a_shortfall_at_flowering_counts_more():
    # Half the need met only in early mid-season (Ky 0.60): 1 - 0.6 x 0.5 = 0.7.
    eta, etm = _sums([1, 1, 1, 0.5, 1, 1])
    assert winter_wheat().factor(eta, etm)[0] == pytest.approx(0.7)


def test_a_stage_with_no_days_does_not_count():
    eta, etm = _sums([1, 1, 0, 1, 1, 1])
    etm[0, 2] = eta[0, 2] = 0.0
    assert winter_wheat().factor(eta, etm)[0] == 1.0


def test_no_water_at_all_gives_zero_not_less():
    eta, etm = _sums([0.0] * 6)
    assert winter_wheat().factor(eta, etm)[0] == 0.0


# --- Whole seasons -------------------------------------------------------------


def _weather(ta=20.0, tx=26.0, pr=0.0, et0=5.0, days=365):
    full = lambda v: np.broadcast_to(np.asarray(v, dtype=float), (1, days)).copy()  # noqa: E731
    return DailyWeather(ta=full(ta), tx=full(tx), pr=full(pr), et0=full(et0))


def test_a_season_with_rain_to_spare_is_not_short_of_water():
    weather = _weather(pr=10.0)
    crop = winter_wheat()
    f = crop.season_factor(weather, crop.soil.reference(weather), np.array([0]), [0], 120)
    assert f.tolist() == [[1.0]]


def test_a_season_with_no_rain_and_an_empty_soil_scores_zero():
    weather = _weather(pr=0.0)
    crop = winter_wheat()
    f = crop.season_factor(weather, crop.soil.reference(weather), np.array([0]), [0], 120)
    assert f.tolist() == [[0.0]]


def test_a_crop_sown_as_the_rains_end_starts_with_the_soil_they_filled():
    # Rain only in the first 100 days. Sown on day 100, the crop starts with a
    # full soil; sown on day 200, with what the reference crop left: nothing.
    pr = np.zeros(365)
    pr[:100] = 10.0
    weather = _weather(pr=pr)
    crop = winter_wheat()
    ref = crop.soil.reference(weather)
    assert ref.water[0, 99] == 100.0
    assert ref.water[0, 199] < 0.01
    f = crop.season_factor(weather, ref, np.array([0]), [100, 200], 60)[0]
    assert 0.0 == f[1] < f[0]


def test_the_reference_balance_is_the_years_steady_cycle():
    # Started empty, the soil is run through years until it repeats; the state
    # at the end of the year is the one the next year starts from.
    pr = np.where(np.arange(365) < 150, 8.0, 0.0)
    weather = _weather(pr=pr, et0=4.0)
    ref = SOIL.reference(weather)
    again = SOIL.run_year(weather, ref.water[:, -1], ref.snow[:, -1])
    assert again.water == pytest.approx(ref.water, abs=0.01)


_WINTER_DAYS = (np.arange(365) < 60) | (np.arange(365) >= 335)


@pytest.mark.parametrize(
    ("soil", "weather"),
    [
        # A deep soil that gains 1 mm a day: about three years to fill.
        (SoilWater(capacity_mm=1000.0, depletion=0.55), _weather(pr=5.0, et0=4.0)),
        # Snow from December, lying over the new year until March.
        (SOIL, _weather(
            ta=np.where(_WINTER_DAYS, -8.0, 10.0), tx=np.where(_WINTER_DAYS, -3.0, 15.0),
            pr=2.0, et0=2.0,
        )),
    ],
    ids=["deep soil", "snow over the new year"],
)  # fmt: skip
def test_the_reference_balance_settles_however_long_it_takes_and_keeps_its_snow(soil, weather):
    ref = soil.reference(weather)
    again = soil.run_year(weather, ref.water[:, -1], ref.snow[:, -1])
    assert again.water == pytest.approx(ref.water, abs=0.01)
    assert again.snow == pytest.approx(ref.snow, abs=0.01)


def test_a_balance_that_never_settles_stops_after_ten_years():
    # A soil far too deep to fill, gaining 1 mm a day: 365 mm more each year.
    ref = SoilWater(capacity_mm=10_000.0, depletion=0.55).reference(_weather(pr=5.0, et0=4.0))
    assert ref.water[0, -1] == pytest.approx(3650.0)


def test_seasons_are_scored_for_each_start_and_each_cell():
    pr = np.stack([np.full(365, 10.0), np.zeros(365)])
    weather = DailyWeather(
        ta=np.full((2, 365), 20.0), tx=np.full((2, 365), 26.0), pr=pr, et0=np.full((2, 365), 5.0)
    )
    crop = winter_wheat()
    f = crop.season_factor(weather, crop.soil.reference(weather), np.array([0, 1]), [0, 180], 90)
    assert f.tolist() == [[1.0, 1.0], [0.0, 0.0]]


def test_only_the_calendars_asked_for_are_run_the_rest_are_left_at_one():
    # A calendar the temperature already rules out needs no water balance.
    pr = np.where(np.arange(365) < 100, 10.0, 0.0)
    weather = DailyWeather(
        ta=np.full((2, 365), 20.0), tx=np.full((2, 365), 26.0),
        pr=np.stack([pr, np.zeros(365)]), et0=np.full((2, 365), 5.0),
    )  # fmt: skip
    crop = winter_wheat()
    ref = crop.soil.reference(weather)
    cells, starts = np.array([0, 1]), [100, 200]
    every = crop.season_factor(weather, ref, cells, starts, 60)
    asked = np.array([[True, False], [False, True]])
    some = crop.season_factor(weather, ref, cells, starts, 60, asked)
    assert some[asked].tolist() == every[asked].tolist()
    assert some[~asked].tolist() == [1.0, 1.0]


def test_a_dormant_day_takes_the_cold_day_kc_on_shared_and_own_calendars():
    # A NaN Kc is a dormant day (winter.py): the reference crop's cold-day Kc, from
    # that day's temperatures. One calendar shared by every row, one per row, and
    # the cold-day Kc written out must agree exactly.
    rng = np.random.default_rng(3)
    ta = rng.normal(2.0, 6.0, (4, 365))
    weather = DailyWeather(
        ta=ta, tx=ta + 5, pr=rng.gamma(1.0, 2.0, (4, 365)), et0=rng.gamma(4.0, 1.0, (4, 365))
    )
    crop = winter_wheat()
    ref = crop.soil.reference(weather)
    rows, starts = np.array([0, 1, 2, 3, 0, 2]), np.array([0, 40, 300, 364, 200, 90])
    kc, stage = crop.calendar(120)
    kc[10:50] = np.nan
    shared = crop.run(weather, ref, rows, starts, kc, stage)
    own = crop.run(weather, ref, rows, starts, np.tile(kc, (6, 1)), np.tile(stage, (6, 1)))
    days = (starts[:, None] + np.arange(120)) % 365
    cold = cold_kc(ta[rows[:, None], days], ta[rows[:, None], days] + 5)
    written = np.where(np.isnan(kc), cold, kc)
    explicit = crop.run(weather, ref, rows, starts, written, np.tile(stage, (6, 1)))
    assert np.array_equal(shared, own) and np.array_equal(shared, explicit)
    zero_kc = crop.run(weather, ref, rows, starts, np.nan_to_num(kc), stage)
    assert not np.array_equal(shared, zero_kc)  # the dormant days were not skipped


def test_snow_free_days_skip_the_snow_balance_and_agree_with_it():
    from groundshift.core.envelope.daily import snow_day

    pr, et0 = np.array([3.0, 0.0]), np.array([4.0, 4.0])
    sb, rain, melt = snow_day(np.zeros(2), np.array([10.0, 12.0]), np.array([15.0, 18.0]), pr, et0)
    assert sb.tolist() == [0.0, 0.0]
    assert rain.tolist() == [3.0, 0.0]
    assert melt.tolist() == [0.0, 0.0]
    # Lying snow still melts on a warm day.
    sb, rain, melt = snow_day(
        np.array([20.0, 0.0]), np.array([3.0, 3.0]), np.array([2.0, 2.0]), pr, et0
    )
    assert melt.tolist() == [11.0, 0.0]


# --- Daily weather from monthly climate ----------------------------------------


def test_daily_weather_spreads_each_months_rain_over_its_days():
    months = xr.DataArray(np.arange(12, dtype=float), dims="month")
    grid = lambda v: v.expand_dims(y=[10.0], x=[20.0]).transpose("y", "x", "month")  # noqa: E731
    rain = xr.DataArray(np.full(12, 310.0), dims="month")
    climate = MonthlyClimate(tmin=grid(months), tmax=grid(months + 10), prec=grid(rain))
    weather, missing = daily_weather(climate.with_et0(hargreaves_monthly(climate)))
    assert weather.ta.shape == (1, 365)
    assert not missing.any()
    # 310 mm in a 31-day month is 10 mm a day; February, 310 / 28. Each on its
    # 15th: days 14 and 45, counted from 0.
    assert weather.pr[0, 14] == pytest.approx(10.0)
    assert weather.pr[0, 45] == pytest.approx(310 / 28)
    assert weather.et0.min() > 0


def test_a_cell_missing_et0_in_any_month_is_missing():
    months = xr.DataArray(np.arange(12, dtype=float), dims="month")
    grid = lambda v: v.expand_dims(y=[10.0], x=[20.0, 21.0]).transpose("y", "x", "month")  # noqa: E731
    climate = MonthlyClimate(tmin=grid(months), tmax=grid(months + 10), prec=grid(months * 10))
    et0 = hargreaves_monthly(climate).copy()
    et0[{"x": 1, "month": 6}] = np.nan  # the second cell, in July
    _, missing = daily_weather(climate.with_et0(et0))
    assert missing.tolist() == [False, True]


def test_the_balance_says_what_it_does_and_what_might_not_be_true():
    water = CropWater.from_profile(WATER_BALANCE, "winter wheat")
    described = water.describe()
    assert described.startswith("GAEZ v4 crop water balance (FAO & IIASA 2021")
    assert "100 mm" in described and "0.55" in described
    caveat = water.caveat()
    for said in ("spread evenly", "reference 100 mm", "humidity and wind"):
        assert said in caveat
    # ET0's method and weakness are the run's, said once (caveats.py).
    assert "Kc x ET0," in described
    assert "Hargreaves" not in described + caveat
