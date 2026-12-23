"""GAEZ v4's agro-climatic constraints (fc3): the yield a crop loses to wetness and frost.

FAO & IIASA (2021), GAEZ v4 Model Documentation (doi:10.4060/cb4744en), Ch. 5
(Module III), with the loss tables of Appendix 5-1 (GAEZv4_Appendices.xlsx,
downloaded by scripts/ingest/download_gaez_tables.py; CC BY-NC 4.0, never
committed). FAO's own Python implementation, PyAEZ (FAO & GIC-AIT, MIT licence;
github.com/gicait/PyAEZ, pyaez/ClimaticConstraints.py, v2.2), settles what the
documentation leaves open, as noted.

1. Wetness: as the moist growing period lengthens, pests, diseases and weeds
   (constraint 'b'), damage to yield formation and quality ('c') and wet
   fields and produce ('d') cost more yield. Each is read from the crop type's
   row for its cycle, input level and regime (rain-fed or irrigated) by the
   wetness indicator LGPagc (below), interpolated linearly between the middles
   of the table's classes (Ch. 5, Tables 5-2 and 5-3: "the parameter values
   shown in each column refer to the mid-point of the respective interval").
   Classes are 30 days wide from 0 (the middle of "1-29" is day 15, of
   "330-364" day 345, as PyAEZ and GAEZ's worked examples place them); the
   last point, day 365, is the "365+" class where the year is per-humid
   (every month's rain at least its ET0, as PyAEZ reads it; GAEZ's 2002 report
   calls "365+" the per-humid regime) and the "365-" class elsewhere.
2. GAEZ gives the losses for a mean annual temperature above 20 °C (Tables
   A5-1.1, A5-1.3) and below 10 °C (A5-1.2, A5-1.4); between, they are
   interpolated linearly, as PyAEZ does (GAEZ's text does not say). PyAEZ picks
   by the coldest month's mean; the tables' titles say mean annual temperature,
   which is used here.
3. Frost ('e'): the frost-free period, days with a mean above 10 °C (LGPt10),
   against the cycle (Table A5-1.5), interpolated the same way. Some perennials
   have their frost row under the year (360 or 365 days: cocoa, coffee, olive,
   rubber) and their wetness rows under their cycle; a season names that row. GAEZ's frost
   rows run past 100% and below 0 so that the line between class middles meets
   its intended values; the loss is limited to 0-100% (PyAEZ does not limit
   it). "n.a." in the tables is no loss.
4. fc3 = min((1 - b)(1 - c)(1 - d), 1 - e) (Ch. 5; PyAEZ takes the minimum).
5. Constraint 'a', yield lost to rainfall varying from year to year, is "not
   applied in the current assessment" (GAEZ v4 runs year by year), and GAEZ
   keeps it only "for use with data sets containing only average rainfall
   data". PyAEZ does not apply it to such data either, and it is not applied
   here: the crop water balance judges drought by crop stage.

The wetness indicator (Ch. 3 and Ch. 5):
- LGP: days with a mean above 5 °C on which the reference crop's ETa is at
  least 0.4 of its ETm, in GAEZ's reference water balance (crop_water.py).
- LGPeq = 14.0 + 293.66 r - 61.25 r^2 for r = P/ET0 (annual) below 2.4, 366
  otherwise ("equivalent LGP", Ch. 3).
- LGPagc = min(120, max(LGP, LGPeq)) up to 120 days of LGP, LGP up to 210,
  max(210, min(LGP, LGPeq)) beyond.

Each season (ecocrop.py, gaez_profile.py, perennial.py, winter.py) measures its
cells once (measure) and multiplies each calendar's score by fc3 for its cycle
(AgroClimatic.factor).
"""

from __future__ import annotations

import copy
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from groundshift.core.envelope.crop_water import Balance, SoilWater
from groundshift.core.envelope.daily import DailyWeather

DATA_DIR = Path(__file__).parents[3] / "data" / "gaez"
WETNESS_FILE = "gaez4_wetness_constraints.csv"
FROST_FILE = "gaez4_frost_constraints.csv"
_DOWNLOAD = "python scripts/ingest/download_gaez_tables.py"

WETNESS_BINS = ("0", "1-29", "30-59", "60-89", "90-119", "120-149", "150-179", "180-209",
                "210-239", "240-269", "270-299", "300-329", "330-364", "365-", "365+")  # fmt: skip
FROST_BINS = WETNESS_BINS[:12] + ("330-365",)
# The middle of each class: 0, then 15, 45 ... 345 for the 30-day classes, and
# 365 for the year-round one (one of "365-" and "365+").
WETNESS_POINTS = np.array([0, *range(15, 346, 30), 365], dtype=float)
FROST_POINTS = np.array([0, *range(15, 346, 30)], dtype=float)

REGIMES = ("rainfed", "irrigated")
_REGIME_WORDS = {"rainfed": "rain-fed", "irrigated": "irrigated"}
INPUT_LEVELS = ("low", "intermediate", "high")
_CONSTRAINTS = ("b", "c", "d")
# The wetness tables' climate column, and the mean annual temperature, °C, at which
# each applies whole; between the two, losses are interpolated (point 2 above).
_WARM = ("above_20c", 20.0)
_COLD = ("below_10c", 10.0)

# GAEZ v4 Ch. 3: LGP days.
_GROWING_C = 5.0
_ETA_SHARE = 0.4
# Equivalent LGP (Ch. 3).
_EQ = (14.0, 293.66, -61.25)
_EQ_HUMID = 2.4
_EQ_DAYS = 366.0
# Frost-free period: days with a mean above 10 °C (Ch. 4, LGPt10).
_FROST_FREE_C = 10.0

# The month (0-11) of each day of a 365-day year.
_MONTH = np.repeat(np.arange(12), (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31))


def growing_period_days(ta: np.ndarray, eta: np.ndarray, etm: np.ndarray) -> np.ndarray:
    """GAEZ's LGP: days above 5 °C with ETa at least 0.4 of ETm, per row."""
    return ((ta > _GROWING_C) & (eta >= _ETA_SHARE * etm)).sum(axis=-1)


def equivalent_lgp(p_over_et0: np.ndarray) -> np.ndarray:
    """GAEZ's equivalent LGP from the annual P/ET0 ratio."""
    r = np.asarray(p_over_et0, dtype=float)
    a, b, c = _EQ
    return np.where(r < _EQ_HUMID, a + b * r + c * r**2, _EQ_DAYS)


def wetness_indicator(lgp: np.ndarray, lgp_eq: np.ndarray) -> np.ndarray:
    """LGPagc, the wetness indicator the loss tables are read by."""
    lgp = np.asarray(lgp, dtype=float)
    lgp_eq = np.asarray(lgp_eq, dtype=float)
    short = np.minimum(120.0, np.maximum(lgp, lgp_eq))
    long = np.maximum(210.0, np.minimum(lgp, lgp_eq))
    return np.where(lgp <= 120, short, np.where(lgp <= 210, lgp, long))


@dataclass(frozen=True)
class Wetness:
    """What the loss tables are read by, per cell.

    lgp_agc: the wetness indicator, days; per_humid: an LGPagc of 365 days or more
    with every month's rain at least its ET0 (read on the "365+" class, else
    "365-"); annual_mean_c: mean annual temperature, °C; frost_free_days: LGPt10,
    days.
    """

    lgp_agc: np.ndarray
    per_humid: np.ndarray
    annual_mean_c: np.ndarray
    frost_free_days: np.ndarray

    def rows(self, index) -> Wetness:
        """The same measures for a subset of cells."""
        return Wetness(
            self.lgp_agc[index], self.per_humid[index],
            self.annual_mean_c[index], self.frost_free_days[index],
        )  # fmt: skip


def measure(weather: DailyWeather, reference: Balance) -> Wetness:
    """Each cell's wetness indicator, per-humidity, mean temperature and
    frost-free days, from its year of weather and GAEZ's reference balance."""
    lgp = growing_period_days(weather.ta, reference.eta, reference.etm)
    p_year, et0_year = weather.pr.sum(axis=1), weather.et0.sum(axis=1)
    # A year without evaporative demand is as wet as can be: LGPeq 366.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(et0_year > 0, p_year / et0_year, np.inf)
    monthly_p = np.stack([weather.pr[:, _MONTH == m].sum(axis=1) for m in range(12)], axis=1)
    monthly_et0 = np.stack([weather.et0[:, _MONTH == m].sum(axis=1) for m in range(12)], axis=1)
    agc = wetness_indicator(lgp, equivalent_lgp(ratio))
    return Wetness(
        lgp_agc=agc,
        per_humid=(agc >= 365) & (monthly_p >= monthly_et0).all(axis=1),
        annual_mean_c=weather.ta.mean(axis=1),
        frost_free_days=(weather.ta > _FROST_FREE_C).sum(axis=1).astype(float),
    )


@dataclass(frozen=True)
class Losses:
    """One crop type's losses for one cycle, input level and regime, in %.

    warm and cold: rows b, c, d (3, 15) above 20 °C and below 10 °C (cold None:
    the warm rows throughout); frost: e (13,), None where it does not apply."""

    warm: np.ndarray
    cold: np.ndarray | None
    frost: np.ndarray | None


def _wetness_loss(rows: np.ndarray, w: Wetness) -> np.ndarray:
    """Interpolated loss of each row (3,) for each cell: (3, cells), %."""
    dry = rows[:, :14]  # ... 330-364, 365-
    wet = np.concatenate([rows[:, :13], rows[:, 14:15]], axis=1)  # ... 330-364, 365+
    out = np.empty((len(rows), len(w.lgp_agc)))
    for k in range(len(rows)):
        lo = np.interp(w.lgp_agc, WETNESS_POINTS, dry[k])
        hi = np.interp(w.lgp_agc, WETNESS_POINTS, wet[k])
        out[k] = np.where(w.per_humid, hi, lo)
    return out


def fc3(losses: Losses, w: Wetness) -> np.ndarray:
    """GAEZ's agro-climatic constraint factor per cell, 0-1 (1 = no loss):
    min((1 - b)(1 - c)(1 - d), 1 - e)."""
    warm = _wetness_loss(losses.warm, w)
    cold = warm if losses.cold is None else _wetness_loss(losses.cold, w)
    # The warm tables' share: 0 at or below 10 °C mean annual temperature, 1 at or
    # above 20 °C, linear between.
    share = np.clip((w.annual_mean_c - _COLD[1]) / (_WARM[1] - _COLD[1]), 0.0, 1.0)
    loss = cold + share * (warm - cold)
    factor = np.prod(1.0 - loss / 100.0, axis=0)
    if losses.frost is not None:
        frost = np.clip(np.interp(w.frost_free_days, FROST_POINTS, losses.frost), 0.0, 100.0)
        factor = np.minimum(factor, 1.0 - frost / 100.0)
    return np.clip(factor, 0.0, 1.0)


def _numbers(row: dict, bins) -> np.ndarray:
    # "n.a." (left empty by the ingest) is no loss.
    return np.array([float(row[b]) if row[b] != "" else 0.0 for b in bins])


class ConstraintTables:
    """GAEZ v4 Appendix 5-1, as scripts/ingest/download_gaez_tables.py writes it."""

    def __init__(self, wetness: dict, frost: dict):
        self._wetness = wetness
        self._frost = frost

    @classmethod
    def load(cls, directory: Path | None = None) -> ConstraintTables:
        """Both tables from directory (default data/gaez/); raises ValueError, naming the
        download script, if either file is missing."""
        directory = Path(DATA_DIR if directory is None else directory)
        paths = (directory / WETNESS_FILE, directory / FROST_FILE)
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise ValueError(
                f"GAEZ v4's agro-climatic constraint tables ({', '.join(missing)}) are not in "
                f"{directory}: download them with `{_DOWNLOAD}` (FAO & IIASA 2021, Appendix "
                "5-1; CC BY-NC 4.0, so they are downloaded, not shipped)."
            )
        wetness, frost = {}, {}
        with open(paths[0], newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["regime"], row["climate"], row["crop"], row["cycle"], row["input"])
                wetness.setdefault(key, {})[row["constraint"]] = _numbers(row, WETNESS_BINS)
        with open(paths[1], newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                # A row that is "n.a." throughout does not apply (Losses.frost None).
                values = (
                    None if all(row[b] == "" for b in FROST_BINS) else _numbers(row, FROST_BINS)
                )
                frost[(row["crop"], row["cycle"])] = values
        return cls(wetness, frost)

    def losses(
        self, crop: str, cycle: str, regime: str, input_level: str, frost_cycle: str | None = None
    ) -> Losses:
        """The crop's wetness losses for its cycle, and its frost row: under frost_cycle
        when the table lists it apart (perennials), else under the cycle.

        Raises ValueError for an unknown input level or regime, or a crop and cycle
        the tables do not list.
        """
        if input_level not in INPUT_LEVELS:
            raise ValueError(
                f"GAEZ agro-climatic constraints: input level '{input_level}' is unknown; "
                f"choose one of {', '.join(INPUT_LEVELS)}."
            )
        if regime not in REGIMES:
            raise ValueError(f"GAEZ agro-climatic constraints: regime '{regime}' is unknown.")
        rows = []
        for climate, _ in (_WARM, _COLD):
            found = self._wetness.get((regime, climate, crop, cycle, input_level))
            if found is None or any(c not in found for c in _CONSTRAINTS):
                raise ValueError(
                    f"GAEZ v4 Appendix 5-1 has no {regime} losses for {crop}, {cycle} days, "
                    f"{input_level} inputs ({climate.replace('_', ' ')})."
                )
            rows.append(np.stack([found[c] for c in _CONSTRAINTS]))
        frost = (crop, frost_cycle or cycle)
        if frost not in self._frost:
            raise ValueError(f"GAEZ v4 Table A5-1.5 has no frost row for {crop}, {frost[1]} days.")
        return Losses(warm=rows[0], cold=rows[1], frost=self._frost[frost])


@dataclass(frozen=True)
class AgroClimatic:
    """A season's agro-climatic constraints: its GAEZ crop type in Appendix 5-1,
    the run's regime and input level, and the soil of GAEZ's reference balance."""

    tables: ConstraintTables
    crop: str
    regime: str
    input_level: str
    soil: SoilWater
    # The cycle Table A5-1.5 lists the crop's frost row under, when not its own.
    frost_cycle: str | None = None

    def losses(self, cycle: str) -> Losses:
        """The losses for a cycle, named as GAEZ's tables name it: its days, or
        "pre+post" days for a winter crop (each season's cycle_names)."""
        return self.tables.losses(
            self.crop, cycle, self.regime, self.input_level, frost_cycle=self.frost_cycle
        )

    def factor(self, wetness: Wetness, cycle: str) -> np.ndarray:
        """fc3 of each cell for a cycle, 0-1."""
        return fc3(self.losses(cycle), wetness)

    def describe(self) -> str:
        """The method, printed with every result."""
        return (
            "GAEZ v4 agro-climatic constraints (FAO & IIASA 2021, Ch. 5; Appendix 5-1), "
            f"{self.input_level} inputs, {_REGIME_WORDS[self.regime]}: "
            "yield lost to pests, diseases and weeds, to damaged yield formation and to wet "
            "fields and produce as the moist growing period lengthens (GAEZ's LGP from the "
            "reference water balance, and its equivalent from annual rainfall over ET0), and "
            "to early and late frost (days above 10 °C), for each crop type and cycle; factor "
            "fc3, 1 = no loss"
        )

    def caveat(self) -> str:
        """What the method cannot see, said with every result."""
        return (
            "GAEZ's loss ratings are expert judgements, not measured here; the growing period "
            "is counted on rain spread evenly over each month, which lengthens it where rain "
            "falls in storms; yield lost to rainfall varying from year to year "
            "(GAEZ's constraint 'a') is not scored, as GAEZ v4 and PyAEZ do not score it"
        )


def with_input_level(profile: dict, level: str | None) -> dict:
    """The profile with its agro-climatic constraints read at this input level (a
    new dict); None keeps the profile's own. GAEZ rates pests, diseases and weeds
    and wet-field losses lower with more inputs (Appendix 5-1). Raises ValueError for
    an unknown level or a profile without agro-climatic constraints."""
    if level is None:
        return profile
    if level not in INPUT_LEVELS:
        raise ValueError(f"Unknown input level '{level}': choose one of {', '.join(INPUT_LEVELS)}.")
    constraints = (profile.get("climate_envelope") or {}).get("agro_climatic_constraints")
    if not constraints:
        raise ValueError(
            "This crop has no GAEZ agro-climatic constraints, the only part of its score the "
            "input level changes."
        )
    result = copy.deepcopy(profile)
    result["climate_envelope"]["agro_climatic_constraints"]["input_level"] = level
    return result
