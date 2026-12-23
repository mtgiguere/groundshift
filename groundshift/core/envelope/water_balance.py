"""Dry months, from monthly rainfall and reference evapotranspiration.

A month is dry when rainfall is below a fraction of ET0, by default half: the
threshold FAO's agro-ecological zoning uses for the growing period (FAO 1996,
Agro-ecological zoning guidelines, Soils Bulletin 73: rains become effective
"once P is equal to, or exceeds, half ET"). This counts dry months; it is not
the full length-of-growing-period procedure, which also adds soil moisture
reserves and requires runs of moist months.

ET0 is the run's (core/envelope/et0.py): the climate carries it, computed by
the method climate_variables.yaml states.
"""

import xarray as xr

from groundshift.core.envelope.et0 import reference_et0
from groundshift.core.envelope.monthly import MonthlyClimate


def dry_months(
    climate: MonthlyClimate, fraction: float = 0.5, et0: xr.DataArray | None = None
) -> xr.DataArray:
    """Months whose rainfall is below `fraction` of ET0. A missing month makes the cell missing.

    The count per cell, 0-12. ET0 is the climate's own unless monthly totals (mm)
    are given, as the Hargreaves check (scripts/check_et0.py) gives both methods'
    totals; without either, raises ValueError.
    """
    if et0 is None:
        et0 = reference_et0(climate)
    known = climate.prec.notnull() & et0.notnull()
    dry = (climate.prec < fraction * et0).where(known)
    return dry.sum("month", skipna=False)
