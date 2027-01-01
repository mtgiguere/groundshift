"""Measure the zone trend rules on real zones, where no ground truth is needed.

Which rule judges a zone's own Landsat trend best (core/opportunity/trend_rules.py:
sign, size, significance or both) is for the ground to say: field observations,
when there are some. Two things can be measured now, on a crop's real zones:

- chance: how often each rule says "agrees" with each cell's years shuffled, so
  that no trend is left but chance. A rule that agrees half the time on
  shuffled years tells little when it agrees on real ones.
- robustness: whether each rule's answer holds under each sensor correction the
  Landsat download kept (scripts/ingest/download_landsat.py --harmonize). An
  answer that turns with the correction reads the correction, not the land.

Shuffled years keep the size rule's floor at its real value: it is a fact of the
processing, not of the years.

--observations instead reads each rule against the region's field observations
(field_observations/; core/observations/rule_check.py): each vegetation record is
judged on the Landsat cells in its box, over its own years, and each rule's hits,
misses and false alarms are counted. This is the yardstick the other two stand in
for.

--restrend takes the rain out first, in either measure: the rules judge RESTREND's
residuals (core/imagery/restrend.py), each cell's NDVI less what its rain explains,
from CHIRPS v3 (scripts/ingest/download_chirps.py). --rain-window (year or best)
and --rain-fit (linear or log) choose how; each is read only with --restrend.

--simulate instead measures the significance test itself on simulated series with
no trend (39 years, lag-1 autocorrelation 0, 0.3 and 0.6): how often Mann-Kendall,
Hamed and Rao's correction as published, and Groundshift's version
(core/imagery/mann_kendall.py) call them trended at 5%.

Usage:
    python -m scripts.check_trend_rules --crop coffee --region ethiopia [--shuffles 1000]
    python -m scripts.check_trend_rules --observations --region ethiopia [--restrend]
    python -m scripts.check_trend_rules --simulate
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from groundshift.core.imagery.chirps import monthly_rain
from groundshift.core.imagery.mann_kendall import (
    autocorrelation,
    average_ranks,
    mann_kendall,
    sen_slope,
)
from groundshift.core.imagery.restrend import (
    RAIN_FITS,
    RAIN_WINDOWS,
    RainChoice,
    trend_without_rain,
)
from groundshift.core.observations.field_observations import ObservationError, load_observations
from groundshift.core.observations.rule_check import RecordCheck, check_record, tally
from groundshift.core.opportunity.trend_rules import ALPHA, TREND_RULES, ZoneJudge
from groundshift.core.opportunity.zone_confidence import GAINING, LOSING
from groundshift.models.describe_result import DescribeResult
from groundshift.models.zone_trend import ZoneTrend


@dataclass(frozen=True)
class Zone:
    """A zone to measure: its label, mask on the score's cells, and direction."""

    label: str
    mask: xr.DataArray
    direction: int


@dataclass(frozen=True)
class Measured:
    """One zone's measures: its cells, what they showed, each rule's answer, each
    rule's share of "agrees" on shuffled years, and each rule's answer under each
    sensor correction."""

    zone: Zone
    cells: int
    evidence: ZoneTrend
    agrees: dict[str, bool]
    chance: dict[str, float]
    by_correction: dict[str, dict[str, bool]]


def measure(
    describe_result: DescribeResult,
    zones: list[Zone],
    *,
    alpha: float = ALPHA,
    shuffles: int = 1000,
    seed: int = 0,
) -> list[Measured]:
    """Each zone's answers, chance rates and answers by correction, for every rule.
    The rules that read a floor are left out when the download kept no region fit
    or no Roy et al. line."""
    yearly = describe_result.trend.yearly
    corrections = yearly.correction.values.tolist()
    rules = [r for r in TREND_RULES if r in ("sign", "significance") or _has_floor(corrections)]
    judges = {rule: ZoneJudge(describe_result, rule, alpha) for rule in rules}
    # One judge computes every map; each rule only reads the evidence its own way.
    base = judges["both" if "both" in judges else "significance"]

    hits = {(z.label, rule): 0 for z in zones for rule in rules}
    rng = np.random.default_rng(seed)
    for _ in range(shuffles):
        shuffled = base.shuffled(rng.permutation(yearly.year.size))
        for zone in zones:
            evidence = shuffled.evidence(zone.mask)
            for rule in rules:
                hits[zone.label, rule] += judges[rule].agrees(evidence, zone.direction)

    measured = []
    for zone in zones:
        evidence = base.evidence(zone.mask)
        by_correction = {}
        for correction in corrections:
            other = base.evidence(zone.mask, correction=correction)
            by_correction[correction] = {
                rule: judges[rule].agrees(other, zone.direction) for rule in rules
            }
        measured.append(
            Measured(
                zone=zone,
                cells=int(np.asarray(zone.mask.values, dtype=bool).sum()),
                evidence=evidence,
                agrees={rule: judges[rule].agrees(evidence, zone.direction) for rule in rules},
                chance={rule: hits[zone.label, rule] / shuffles for rule in rules},
                by_correction=by_correction,
            )
        )
    return measured


def _has_floor(corrections: list[str]) -> bool:
    return {"region", "roy2016"} <= set(corrections)


def report(measured: list[Measured], harmonize: str, alpha: float, shuffles: int) -> None:
    """Print each zone's measures, then each rule's over the zones with cells: a zone
    with none has nothing to judge, and its 0% chance would lower the rest."""
    rules = list(measured[0].agrees) if measured else []
    corrections = list(measured[0].by_correction) if measured else []
    print(f"Trend under the {harmonize} correction; significance at alpha {alpha:g}.")
    print(f"Chance: the share of {shuffles} shuffles of each cell's years that agree.")
    print(f"By correction ({', '.join(corrections)}): + agrees, . does not.")
    print()
    for m in measured:
        if m.cells == 0:
            print(f"  {m.zone.label}  0 cells: nothing to judge")
            continue
        e = m.evidence
        slope = "n/a" if e.slope is None else f"{e.slope:+.5f}"
        floor = "" if e.floor is None else f"  floor {e.floor:.5f}"
        p = "" if e.test is None else f"  p {e.test.p:.3f}"
        print(f"  {m.zone.label}  {m.cells} cells  trend {slope}/yr{floor}{p}")
        for rule in rules:
            under = "".join("+" if m.by_correction[c][rule] else "." for c in corrections)
            answer = "agrees" if m.agrees[rule] else "does not"
            chance = f"chance {m.chance[rule]:6.1%}"
            print(f"      {rule:<12} {answer:<9} {chance}   by correction {under}")
    judged = [m for m in measured if m.cells > 0]
    print()
    print(f"Over the {len(judged)} zones with cells:")
    for rule in rules:
        agree = sum(m.agrees[rule] for m in judged)
        chances = [m.chance[rule] for m in judged]
        turns = sum(len({m.by_correction[c][rule] for c in corrections}) > 1 for m in judged)
        by = {c: sum(m.by_correction[c][rule] for m in judged) for c in corrections}
        under = ", ".join(f"{c} {n}" for c, n in by.items())
        spread = f"{min(chances):.1%}-{max(chances):.1%}" if chances else "n/a"
        print(
            f"  {rule:<12} agrees in {agree}; chance {spread}; agrees by correction: {under}; "
            f"the answer turns with the correction in {turns}"
        )


# ---------------------------------------------------------------------------
# --observations: each rule against what people on the ground saw
# ---------------------------------------------------------------------------

_OBSERVATIONS = Path(__file__).parents[1] / "field_observations"


def observation_checks(
    region: str,
    alpha: float,
    folder: Path = _OBSERVATIONS,
    landsat=None,
    restrend: RainChoice | None = None,
    rain: xr.DataArray | None = None,
) -> tuple[str | None, list[RecordCheck]]:
    """The trend's own correction, and each of the region's field observations
    judged by every rule the Landsat download can serve: on RESTREND's residuals
    under restrend, with rain (monthly) read from the region's CHIRPS file unless
    given.

    Raises FileNotFoundError without the yearly Landsat file (or, with restrend,
    the CHIRPS file), and ObservationError for a file the format refuses."""
    from groundshift.cli import imagery_sources
    from groundshift.models.time_range import TimeRange
    from groundshift.regions.resolver import resolve_region

    records = [o for o in load_observations(folder) if o.region == region]
    if not records:
        return None, []
    if landsat is None:
        _, landsat = imagery_sources(region, ["landsat"])
    # The source reads the whole yearly file; it does not use the time range.
    whole = TimeRange(start=datetime(1985, 1, 1), end=datetime(2023, 12, 31))
    yearly = landsat.fetch("ndvi_years", resolve_region(region), whole)
    if restrend is None:
        return yearly.attrs.get("harmonize"), [
            check_record(yearly, o, TREND_RULES, alpha) for o in records
        ]
    if rain is None:
        rain = monthly_rain(region)
    return yearly.attrs.get("harmonize"), [
        check_record(yearly, o, TREND_RULES, alpha, rain, restrend) for o in records
    ]


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def report_observations(
    checks: list[RecordCheck],
    region: str,
    harmonize: str | None,
    alpha: float,
    restrend: RainChoice | None = None,
) -> None:
    """Print each record with what its cells showed and each rule's verdict, then
    each rule's tally over the records judged."""
    if not checks:
        print(
            f"No field observations for {region} in field_observations/: nothing to check "
            "the rules against yet (field_observations/TEMPLATE.yaml says how to add some)."
        )
        return
    print(f"Field observations against the trend rules, {region}: each record's own years,")
    if restrend is None:
        print(f"the trend under the {harmonize} correction, significance at alpha {alpha:g}.")
    else:
        print(f"the trend under the {harmonize} correction, significance at alpha {alpha:g},")
        print(f"with rain taken out (RESTREND: {restrend.label()}; CHIRPS v3).")
    print()
    for c in checks:
        o = c.observation
        label = f"  {o.file.stem}: {o.id}  {o.seen} {o.years[0]}-{o.years[1]}"
        if c.skipped:
            print(f"{label}  not judged: {c.skipped}")
            continue
        e = c.evidence
        slope = "n/a" if e.slope is None else f"{e.slope:+.5f}"
        floor = "" if e.floor is None else f"  floor {e.floor:.5f}"
        p = "" if e.test is None else f"  p {e.test.p:.3f}"
        rain = (
            ""
            if c.explained is None
            else f", rain explains {c.explained} ({c.falls} fall with rain)"
        )
        before = "" if c.with_rain is None else f" ({c.with_rain:+.5f} with the rain in)"
        print(
            f"{label}  {c.cells} cells{rain}, {c.years} years  trend {slope}/yr{before}{floor}{p}"
        )
        print("      " + ", ".join(f"{rule} {verdict}" for rule, verdict in c.verdicts.items()))
    rules = list(next((c.verdicts for c in checks if c.verdicts), {}))
    print()
    if not rules:
        print("No record could be judged.")
        return
    first = tally(checks, rules[0])
    print(f"Over {_count(first.changes, 'record')} of change and {first.unchanged} of no change:")
    for rule in rules:
        t = tally(checks, rule)
        print(
            f"  {rule:<12} saw {t.hits} of {t.changes} ({t.wrong_way} the wrong way, "
            f"{t.missed} missed); called {t.false_alarms} of {t.unchanged} unchanged a change"
        )


# ---------------------------------------------------------------------------
# --simulate: the significance test on series with no trend
# ---------------------------------------------------------------------------

_Z_975 = 1.959963984540054


def false_alarms(rho: float, trials: int = 3000, seed: int = 1, n: int = 39) -> dict[str, float]:
    """The share of trendless AR(1) series (lag-1 autocorrelation rho, n years) that
    each version of the test calls trended at 5%, and the share whose variance the
    published correction turns negative (counted as not trended)."""
    rng = np.random.default_rng(seed)
    years = np.arange(n, dtype=float)
    i, j = np.triu_indices(n, k=1)
    k = np.arange(1, n)
    plain_variance = n * (n - 1) * (2 * n + 5) / 18
    counts = {"Mann-Kendall": 0, "Hamed and Rao as published": 0, "Groundshift's": 0}
    negative = 0
    for _ in range(trials):
        noise = rng.normal(size=n)
        series = np.empty(n)
        series[0] = noise[0]
        for t in range(1, n):
            series[t] = rho * series[t - 1] + noise[t]
        s = int(np.sign(series[j] - series[i]).sum())
        rho_k = autocorrelation(average_ranks(series - sen_slope(years, series) * years))
        kept = np.where(np.abs(rho_k) > _Z_975 / math.sqrt(n), rho_k, 0.0)
        published = 1 + 2 / (n * (n - 1) * (n - 2)) * float(
            ((n - k) * (n - k - 1) * (n - k - 2) * kept).sum()
        )
        counts["Mann-Kendall"] += _p(s, plain_variance) < 0.05
        if published > 0:
            counts["Hamed and Rao as published"] += _p(s, plain_variance * published) < 0.05
        else:
            negative += 1
        counts["Groundshift's"] += mann_kendall(years, series).p < 0.05
    rates = {name: count / trials for name, count in counts.items()}
    rates["published variance negative"] = negative / trials
    return rates


def _p(s: int, variance: float) -> float:
    if s == 0:
        return 1.0
    return math.erfc(abs((s - math.copysign(1, s)) / math.sqrt(variance)) / math.sqrt(2))


def simulate(trials: int, seed: int) -> None:
    print(f"Share of {trials} simulated 39-year series with no trend called trended at 5%:")
    for rho in (0.0, 0.3, 0.6):
        rates = false_alarms(rho, trials=trials, seed=seed)
        shares = ", ".join(f"{name} {share:.1%}" for name, share in rates.items())
        print(f"  lag-1 autocorrelation {rho:.1f}: {shares}")


# ---------------------------------------------------------------------------
# A crop's real zones
# ---------------------------------------------------------------------------


def real_zones(crop: str, region: str) -> tuple[DescribeResult, list[Zone]]:
    """Describe (with the Landsat trend), predict and prescribe as the CLI runs them
    by default, rain-fed; every opportunity and loss zone."""
    from groundshift.cli import (
        _CMIP6_HORIZONS,
        _CMIP6_SCENARIOS,
        _CMIP6_TIME_RANGE,
        _PROFILES_DIR,
        baseline_source,
        future_source,
        imagery_sources,
    )
    from groundshift.core.envelope.water import for_water_regime
    from groundshift.core.envelope.worldclim_future_source import DEFAULT_GCMS as GCMS
    from groundshift.core.envelope.worldclim_future_source import period_label
    from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
    from groundshift.core.opportunity.gain_zone_detector import GainZoneDetector
    from groundshift.core.opportunity.loss_zone_detector import LossZoneDetector
    from groundshift.core.phases.describe import DescribePhaseRunner
    from groundshift.core.phases.predict import PredictPhaseRunner
    from groundshift.core.phases.prescribe import PrescribePhaseRunner
    from groundshift.plugins.registry import PluginRegistry
    from groundshift.regions.resolver import resolve_region

    bbox = resolve_region(region)
    profile = for_water_regime(load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml"), "rainfed")
    baseline, baseline_range = baseline_source()
    _, landsat = imagery_sources(region, ["landsat"])
    describe = DescribePhaseRunner(baseline, PluginRegistry(), landsat_source=landsat).run(
        profile, bbox, baseline_range
    )
    predict = PredictPhaseRunner(
        future_source(GCMS), PluginRegistry(), scenarios=_CMIP6_SCENARIOS, horizons=_CMIP6_HORIZONS
    ).run(profile, bbox, _CMIP6_TIME_RANGE)
    prescribe = PrescribePhaseRunner().run(describe, predict)
    zones = []
    for kind, detector, direction in (
        ("opportunity", GainZoneDetector(), GAINING),
        ("loss", LossZoneDetector(), LOSING),
    ):
        for z in detector.detect(describe, prescribe).zones:
            label = f"{kind:<11} {z.scenario} {period_label(z.horizon_year)}"
            zones.append(Zone(label=label, mask=z.mask, direction=direction))
    return describe, zones


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--crop")
    parser.add_argument("--region")
    parser.add_argument("--shuffles", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--trials", type=int, default=3000)
    parser.add_argument("--observations", action="store_true")
    parser.add_argument("--restrend", action="store_true")
    parser.add_argument("--rain-window", choices=RAIN_WINDOWS)
    parser.add_argument("--rain-fit", choices=RAIN_FITS)
    args = parser.parse_args()
    if not args.restrend and (args.rain_window or args.rain_fit):
        raise SystemExit("--rain-window and --rain-fit choose how --restrend takes the rain out.")
    restrend = (
        RainChoice(args.rain_window or "year", args.rain_fit or "linear") if args.restrend else None
    )
    if args.simulate:
        simulate(args.trials, seed=1)
        return
    if args.observations:
        if not args.region:
            raise SystemExit("--observations reads a region's field observations: add --region.")
        try:
            harmonize, checks = observation_checks(args.region, args.alpha, restrend=restrend)
        except FileNotFoundError as exc:
            raise SystemExit(f"Required data not found: {exc}")
        except ObservationError as exc:
            raise SystemExit(f"Refused: {exc}")
        report_observations(checks, args.region, harmonize, args.alpha, restrend)
        return
    if not (args.crop and args.region):
        raise SystemExit("--crop and --region name the zones to measure (or --simulate).")
    describe, zones = real_zones(args.crop, args.region)
    if describe.trend is None or describe.trend.yearly is None:
        raise SystemExit("No yearly Landsat NDVI: run python scripts/ingest/download_landsat.py.")
    if restrend is not None:
        try:
            rain = monthly_rain(args.region)
        except FileNotFoundError as exc:
            raise SystemExit(f"Required data not found: {exc}")
        trend = trend_without_rain(describe.trend, rain, restrend, args.alpha)
        describe = replace(describe, trend=trend)
        print(f"With rain taken out (RESTREND: {restrend.label()}; CHIRPS v3).")
    measured = measure(describe, zones, alpha=args.alpha, shuffles=args.shuffles, seed=args.seed)
    report(measured, describe.trend.yearly.attrs.get("harmonize", "?"), args.alpha, args.shuffles)


if __name__ == "__main__":
    main()
