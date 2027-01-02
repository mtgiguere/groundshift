"""The per-cell least-squares trend of yearly NDVI: scripts/ingest/download_landsat.py
fits it for the trend file, and the trend rules, RESTREND and the field record
check fit it again on the years they judge."""

import xarray as xr


def ols_slope(annual_ndvi: xr.DataArray) -> xr.DataArray:
    """OLS slope per pixel (NDVI/year) over the years the pixel was seen.

    annual_ndvi has a 'time' dimension of integer years; a year with no clear
    scene is NaN. Each pixel is fitted on its own years, with its own means:
    slope = sum((year - mean year)(ndvi - mean ndvi)) / sum((year - mean year)²).
    A missing year is left out, not read as NDVI 0. A pixel seen in fewer than two
    years has no slope (NaN): one point fixes no line.
    """
    seen = annual_ndvi.notnull()
    years = xr.DataArray(annual_ndvi.coords["time"].values.astype(float), dims=["time"]).where(seen)
    from_mean_year = years - years.mean(dim="time")
    from_mean_ndvi = annual_ndvi - annual_ndvi.mean(dim="time")
    spread = (from_mean_year**2).sum(dim="time").where(seen.sum(dim="time") >= 2)
    return (from_mean_year * from_mean_ndvi).sum(dim="time") / spread
