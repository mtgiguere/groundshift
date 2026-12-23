"""WorldClim 2.1's monthly baselines: its 1970-2000 normals, or any period of 1960-2021.

Each provider gives monthly climate (monthly.py) on WorldClim's grid; at 10′, the
default, its CMIP6 projections share that grid, so current and future line up
cell for cell.
"""

import re
from pathlib import Path

import numpy as np
import rioxarray
import xarray as xr

from groundshift.core.envelope.monthly import MonthlyClimate, MonthlyClimateProvider
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

# WorldClim's historical monthly weather (CRU-TS 4.06) covers these years.
HISTORICAL_FIRST_YEAR, HISTORICAL_LAST_YEAR = 1960, 2021


def parse_period(period: str) -> tuple[int, int]:
    """'1981-2000' -> (1981, 2000), within the years the historical data covers.

    Raises ValueError for anything else.
    """
    match = re.fullmatch(r"(\d{4})-(\d{4})", period)
    start, end = (int(match[1]), int(match[2])) if match else (0, 0)
    if not match or not (HISTORICAL_FIRST_YEAR <= start <= end <= HISTORICAL_LAST_YEAR):
        raise ValueError(
            f"Period '{period}' must be START-END within "
            f"{HISTORICAL_FIRST_YEAR}-{HISTORICAL_LAST_YEAR}, e.g. 1981-2000."
        )
    return start, end


class WorldClimNormalsProvider(MonthlyClimateProvider):
    """WorldClim 2.1 monthly climate normals: the 1970-2000 average of each month.

    Files: base_dir/wc2.1_{resolution}_{tmin|tmax|prec}_{01..12}.tif, as
    downloaded by scripts/ingest/download_worldclim.py. Fill values become NaN.
    """

    def __init__(self, base_dir: Path, resolution: str = "10m") -> None:
        self._dir = Path(base_dir)
        self._resolution = resolution

    def provenance(self) -> str:
        return f"WorldClim 2.1 monthly climate normals, 1970-2000 average ({self._resolution})"

    def _download_command(self) -> str:
        """The command that fetches this provider's files, named when one is missing."""
        return "python scripts/ingest/download_worldclim.py"

    def monthly(self, region: BoundingBox, time_range: TimeRange | None = None) -> MonthlyClimate:
        return MonthlyClimate(
            tmin=self.read("tmin", region),
            tmax=self.read("tmax", region),
            prec=self.read("prec", region),
        )

    def read(self, variable: str, region: BoundingBox) -> xr.DataArray:
        """One monthly variable's 12 grids over the region (tmin, tmax, prec, or
        another WorldClim publishes as monthly files, such as vapr)."""
        months = []
        for month in range(1, 13):
            path = self._dir / f"wc2.1_{self._resolution}_{variable}_{month:02d}.tif"
            if not path.exists():
                raise FileNotFoundError(
                    f"WorldClim monthly file not found: {path}\nRun: {self._download_command()}"
                )
            with rioxarray.open_rasterio(path, masked=True) as src:
                months.append(
                    src.squeeze("band", drop=True)
                    .rio.clip_box(
                        minx=region.min_lon,
                        miny=region.min_lat,
                        maxx=region.max_lon,
                        maxy=region.max_lat,
                    )
                    .astype("float64")
                    .load()
                )
        return xr.concat(months, dim="month").assign_coords(month=np.arange(1, 13))


class WorldClimHistoricalProvider(WorldClimNormalsProvider):
    """Any period of 1960-2021, averaged from WorldClim's historical monthly weather.

    Reads base_dir/<period>/, written by
    scripts/ingest/download_worldclim_historical.py. The data is CRU-TS 4.06
    downscaled onto WorldClim's grid; over 1970-2000, 90% of land cells agree
    with WorldClim's published normals within about 0.1 °C (monthly maximum
    temperature). The CLI's default baseline, 1981-2000, is one of FAO GAEZ
    v5's historical periods (1981-2000 and 2001-2020). Raises ValueError for a
    period outside 1960-2021.
    """

    def __init__(self, base_dir: Path, period: str, resolution: str = "10m") -> None:
        parse_period(period)
        super().__init__(Path(base_dir) / period, resolution)
        self._period = period

    def provenance(self) -> str:
        return (
            "WorldClim 2.1 historical monthly weather (CRU-TS 4.06), "
            f"{self._period} average ({self._resolution})"
        )

    def _download_command(self) -> str:
        return f"python scripts/ingest/download_worldclim_historical.py --period {self._period}"
