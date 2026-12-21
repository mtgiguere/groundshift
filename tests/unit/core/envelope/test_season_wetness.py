"""Each season judged on wetness and frost too: GAEZ v4's agro-climatic constraints.

GAEZ multiplies each crop type's yield by fc3 for its cycle (Ch. 5), before the
best crop calendar is chosen; so does every season here, with or without the
crop water balance (an irrigated run keeps fc3 but not the balance).
"""

import numpy as np
import pytest

from groundshift.core.envelope.agro_climatic import Wetness
from groundshift.core.envelope.crop_water import SoilWater
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.gaez_profile import ProfileSeason
from groundshift.core.envelope.winter import WinterSeason
from tests.unit.core.envelope.test_gaez_profile import SUBTROPICAL_WHEAT
from tests.unit.core.envelope.test_season_water import (
    _KANSAS,
    _SANLIURFA,
    ECOCROP_WHEAT,
    SPRING,
    WINTER,
    _climate,
    _FixedWater,
    _value,
)
from tests.unit.core.envelope.test_winter import WINTER_WHEAT


class _FixedWetness:
    """An fc3 that depends only on the cycle, to test how seasons use it."""

    def __init__(self, by_cycle: dict[str, float]) -> None:
        self.by_cycle = by_cycle
        self.soil = SoilWater(100.0, 0.55)
        self.crop = "a GAEZ crop type"
        self.asked: list[str] = []

    def factor(self, wetness, cycle: str) -> np.ndarray:
        assert isinstance(wetness, Wetness)
        self.asked.append(cycle)
        return np.full(len(wetness.lgp_agc), self.by_cycle[cycle])


class TestEcocropSeason:
    def test_the_season_is_multiplied_by_fc3_for_its_cycle(self):
        # 25 °C all year: every half-month scores 0.5 on temperature.
        climate = _climate(25.0, 100.0)
        wetness = _FixedWetness({"120": 0.6})
        season = EcocropSeason.from_profile(ECOCROP_WHEAT, wetness=wetness)
        assert _value(season, climate) == pytest.approx(0.5 * 0.6)
        assert set(wetness.asked) == {"120"}

    def test_with_water_too_fc3_multiplies_the_smaller_of_temperature_and_water(self):
        climate = _climate(25.0, 100.0)
        season = EcocropSeason.from_profile(
            ECOCROP_WHEAT, water=_FixedWater(SPRING, 0.3), wetness=_FixedWetness({"120": 0.5})
        )
        assert _value(season, climate) == pytest.approx(0.3 * 0.5)

    def test_the_definition_names_the_constraints(self):
        season = EcocropSeason.from_profile(ECOCROP_WHEAT, wetness=_FixedWetness({}))
        assert "wetness and frost: GAEZ v4 agro-climatic constraints, a GAEZ crop type" in (
            season.calculator().definition
        )


class TestWinterSeason:
    def test_each_cycle_is_multiplied_by_its_own_fc3_before_the_best_is_chosen(self):
        climate = _climate(_KANSAS, 50.0, y=38.0)
        cycles = [f"{c['pre_days']}+{c['post_days']}" for c in WINTER_WHEAT["cycles"]]
        # Only the first cycle escapes its constraints: the season scores it alone.
        wetness = _FixedWetness({c: (1.0 if i == 0 else 0.0) for i, c in enumerate(cycles)})
        first_only = {**WINTER_WHEAT, "cycles": WINTER_WHEAT["cycles"][:1]}
        expected = _value(WinterSeason.from_profile(first_only), climate)
        got = _value(WinterSeason.from_profile(WINTER_WHEAT, wetness=wetness), climate)
        assert got == pytest.approx(expected)
        assert set(wetness.asked) == set(cycles)

    def test_water_and_fc3_both_multiply(self):
        climate = _climate(_KANSAS, 50.0, y=38.0)
        alone = _value(WinterSeason.from_profile(WINTER_WHEAT), climate)
        cycles = {f"{c['pre_days']}+{c['post_days']}": 0.5 for c in WINTER_WHEAT["cycles"]}
        season = WinterSeason.from_profile(
            WINTER_WHEAT, water=_FixedWater(WINTER, 0.8), wetness=_FixedWetness(cycles)
        )
        assert _value(season, climate) == pytest.approx(alone * 0.8 * 0.5)


class TestProfileSeason:
    def test_each_cycle_is_multiplied_by_its_own_fc3_before_the_best_is_chosen(self):
        climate = _climate(_SANLIURFA, 40.0)
        days = [str(c["days"]) for c in SUBTROPICAL_WHEAT["cycles"]]
        wetness = _FixedWetness({d: (1.0 if d == days[-1] else 0.0) for d in days})
        last_only = {**SUBTROPICAL_WHEAT, "cycles": SUBTROPICAL_WHEAT["cycles"][-1:]}
        expected = _value(ProfileSeason.from_profile(last_only), climate)
        assert expected > 0
        got = _value(ProfileSeason.from_profile(SUBTROPICAL_WHEAT, wetness=wetness), climate)
        assert got == pytest.approx(expected)

    def test_fc3_scales_the_season(self):
        climate = _climate(_SANLIURFA, 40.0)
        alone = _value(ProfileSeason.from_profile(SUBTROPICAL_WHEAT), climate)
        wetness = _FixedWetness({str(c["days"]): 0.25 for c in SUBTROPICAL_WHEAT["cycles"]})
        season = ProfileSeason.from_profile(SUBTROPICAL_WHEAT, wetness=wetness)
        assert _value(season, climate) == pytest.approx(0.25 * alone)

    def test_the_definition_names_the_constraints(self):
        season = ProfileSeason.from_profile(SUBTROPICAL_WHEAT, wetness=_FixedWetness({}))
        assert "wetness and frost: GAEZ v4 agro-climatic constraints" in (
            season.calculator().definition
        )
