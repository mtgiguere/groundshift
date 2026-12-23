"""Made-up GAEZ v4 agro-climatic constraint tables for unit tests.

FAO's tables (Appendix 5-1) are CC BY-NC 4.0: they are downloaded at setup
(scripts/ingest/download_gaez_tables.py), never shipped, and CI never fetches
them. Unit tests use these instead, in the downloaded files' layout. They lose
nothing by default, so a test of something else sees fc3 = 1; the real tables
are measured in the integration tests.
"""

import csv
from pathlib import Path

import yaml

from groundshift.core.envelope.agro_climatic import (
    FROST_BINS,
    FROST_FILE,
    INPUT_LEVELS,
    REGIMES,
    WETNESS_BINS,
    WETNESS_FILE,
)
from groundshift.core.envelope.ecocrop import EcocropSeason
from groundshift.core.envelope.gaez_profile import ProfileSeason
from groundshift.core.envelope.water import season_blocks
from groundshift.core.envelope.winter import WinterSeason

PROFILES_DIR = Path(__file__).parents[2] / "crop_profiles"
_SEASONS = {"ecocrop": EcocropSeason, "gaez_winter": WinterSeason, "gaez_profile": ProfileSeason}


def cycle_names(block: dict) -> tuple[str, ...]:
    """The cycles a season block asks the tables for: a perennial's own, and the
    one its frost row is listed under when that differs."""
    if block["method"] == "gaez_perennial":
        frost = block.get("frost_cycle_days")
        return (str(block["cycle_days"]),) + (() if frost is None else (str(frost),))
    return _SEASONS[block["method"]].from_profile(block).cycle_names


def profile_crop_cycles(directory: Path = PROFILES_DIR) -> set[tuple[str, str]]:
    """Every (GAEZ crop type, cycle) the shipped crop profiles name."""
    pairs = set()
    for path in sorted(directory.glob("*.yaml")):
        envelope = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get(
            "climate_envelope"
        ) or {}
        for _, block in season_blocks(envelope):
            if block.get("agro_climatic"):
                pairs |= {(block["agro_climatic"], c) for c in cycle_names(block)}
    return pairs


def write_tables(directory: Path, crop_cycles, loss: float = 0.0, frost=None) -> Path:
    """Tables giving every (crop, cycle) the same loss in every class, regime,
    climate and input level, and frost (13 values) or none ("n.a.")."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / WETNESS_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["regime", "climate", "crop", "cycle", "input", "constraint", *WETNESS_BINS])
        for crop, cycle in sorted(crop_cycles):
            for regime in REGIMES:
                for climate in ("above_20c", "below_10c"):
                    for level in INPUT_LEVELS:
                        for constraint in "abcd":
                            row = [regime, climate, crop, cycle, level, constraint]
                            w.writerow(row + [f"{loss:g}"] * len(WETNESS_BINS))
    with open(directory / FROST_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop", "cycle", "input", "constraint", *FROST_BINS])
        values = [""] * len(FROST_BINS) if frost is None else [f"{v:g}" for v in frost]
        for crop, cycle in sorted(crop_cycles):
            w.writerow([crop, cycle, "all", "e", *values])
    return directory
