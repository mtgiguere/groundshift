"""RESTREND: the trend of what rain does not explain in each cell's yearly NDVI.

A wet run of years greens the land and a dry run browns it, with no change in the
land itself. RESTREND (Evans & Geerken 2004, Journal of Arid Environments
57:535-554; Wessels et al. 2007, Journal of Arid Environments 68:271-297, section
3.9) takes the rain out first. Each cell's yearly NDVI is fitted by least squares
on each year's rain, and the residuals (observed less fitted) carry the trend.
Wessels et al. found the fit weakest where rain is high (above about 700 mm), so
the method is for land where rain limits growth.

The rules follow the R package TSS.RESTREND (Burrell et al. 2017, Remote Sensing
of Environment, doi:10.1016/j.rse.2017.05.018; its RESTREND function, version
0.3.1, read on CRAN December 31, 2026):
- the fit is linear in rain;
- a cell whose fit is not significant at alpha is indeterminate, and has no
  residuals;
- a cell whose NDVI falls significantly with rain has none either, since that is
  "unexpected" where rain limits growth.
The trend rules (core/opportunity/trend_rules.py) then judge the residuals as they
judge NDVI.

Two choices (RainChoice), each with a default:
- window: which rain a year's NDVI is fitted on.
  - year (the default): the NDVI's own calendar year, January to December, as
    Wessels et al. fitted each growing season's NDVI on that season's rain. A
    Groundshift choice; no source sets it for a calendar-year NDVI.
  - best: TSS.RESTREND's search. Each cell takes the window, of 1 to MAX_MONTHS
    months ending 0 to MAX_OFFSET months before the year's end, whose fit
    explains most (R²) with NDVI rising with rain, or explains most if none
    rises. The package's example searches 12 and 4 months. It anchors them at
    the month NDVI peaks; Landsat's yearly NDVI is a median over the year, so
    they are anchored at December here (a Groundshift choice). A tie goes to the
    window ending later, then to the longer one.
- fit: linear (the default, TSS.RESTREND's lm) or log, NDVI on the log of rain
  (Wessels et al. 2007, section 3.5), since growth may stop rising in step at high
  rain. A year with no rain has no log and is left out.

The calendar year's p is the slope's t-test with n - 2 degrees of freedom (core/
imagery/student_t.py), as R's lm reports it. Its alpha is the trend test's, as
TSS.RESTREND uses one level for all its tests.

The best window's p allows for the search, where TSS.RESTREND's does not: the best
of many windows passes a single window's t-test by chance far more often than
alpha says. Each cell's NDVI years are shuffled SHUFFLES times, every window is
fitted again, and p is the share of shuffles (the real order counted as one) whose
closest window correlates with NDVI, either way, at least as closely as the window
kept. This is the max-statistic permutation test (Westfall & Young 1993,
Resampling-Based Multiple Testing). Its p is never below 1 / (SHUFFLES + 1), so a
smaller alpha passes no cell. SHUFFLES is a Groundshift choice.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from groundshift.core.imagery.student_t import two_sided_p
from groundshift.core.imagery.trend import ols_slope
from groundshift.models.trend_result import TrendResult

RAIN_WINDOWS = ("year", "best")
RAIN_FITS = ("linear", "log")
MAX_MONTHS = 12
MAX_OFFSET = 4
ALPHA = 0.05
SHUFFLES = 999  # of each cell's years, for the best window's p
# Fewest years with both NDVI and rain for a fit: a slope's t-test needs one degree
# of freedom, n - 2.
MIN_FIT_YEARS = 3
FITS, NO_FIT, FALLS = 1, 0, -1


@dataclass(frozen=True)
class RainChoice:
    """Which rain each year's NDVI is fitted on, and how. Raises ValueError for a
    window or fit not offered."""

    window: str = "year"
    fit: str = "linear"

    def __post_init__(self) -> None:
        if self.window not in RAIN_WINDOWS:
            raise ValueError(f"the rain window is year or best, not {self.window!r}")
        if self.fit not in RAIN_FITS:
            raise ValueError(f"the rain fit is linear or log, not {self.fit!r}")

    def label(self) -> str:
        """The choice in a few words, for a report."""
        window = "calendar-year rain" if self.window == "year" else "each cell's best rain window"
        return f"{window}, {self.fit} fit"

    def describe(self, alpha: float) -> str:
        """How the residuals were made, for a file tag or a report."""
        window = (
            "each calendar year's rain"
            if self.window == "year"
            else f"the rain of each cell's best window (1-{MAX_MONTHS} months ending up "
            f"to {MAX_OFFSET} months before December)"
        )
        fit = "" if self.fit == "linear" else "the log of "
        search = (
            ""
            if self.window == "year"
            else f"; significance allows for the window search by {SHUFFLES} shuffles of each "
            "cell's years (Westfall & Young 1993)"
        )
        return (
            f"RESTREND: each cell's yearly NDVI less its least-squares fit on {fit}{window}, "
            f"where the fit is significant at {alpha:g} and NDVI rises with rain; none "
            f"elsewhere (Evans & Geerken 2004; Wessels et al. 2007; TSS.RESTREND){search}"
        )


@dataclass(frozen=True)
class RainFit:
    """One NDVI series' rain fit, cell by cell. residuals (year, y, x) is NaN except
    where status is FITS. status, slope (NDVI per mm, or per log mm), p, r2, and
    the window kept (months long, ending offset months before December) are each
    (y, x)."""

    residuals: xr.DataArray
    status: xr.DataArray
    slope: xr.DataArray
    p: xr.DataArray
    r2: xr.DataArray
    months: xr.DataArray
    offset: xr.DataArray


def yearly_rain(monthly: xr.DataArray, months: int, offset: int) -> xr.DataArray:
    """Each year's rain (year, y, x): the sum of the months months ending offset
    months before that year's December. A window with a month missing, or
    reaching before the first month, has none (NaN)."""
    times = pd.DatetimeIndex(monthly.time.values)
    first, last = times.min().year, times.max().year
    full = pd.date_range(f"{first}-01-01", f"{last}-12-01", freq="MS")
    values = monthly.reindex(time=full).transpose("time", "y", "x").values.astype(float)
    sums = np.lib.stride_tricks.sliding_window_view(values, months, axis=0).sum(axis=-1)
    years = np.arange(first, last + 1)
    start = (years - first) * 12 + (11 - offset) - months + 1
    out = np.full((len(years),) + values.shape[1:], np.nan)
    inside = start >= 0
    out[inside] = sums[start[inside]]
    return xr.DataArray(
        out, dims=("year", "y", "x"), coords={"year": years, "y": monthly.y, "x": monthly.x}
    )


def rain_fit(
    ndvi: xr.DataArray,
    monthly: xr.DataArray,
    choice: RainChoice = RainChoice(),
    alpha: float = ALPHA,
) -> RainFit:
    """Fit each cell's yearly NDVI (year, y, x) on its rain. monthly (time, y, x),
    in mm, must be on the NDVI's cells."""
    ndvi = ndvi.transpose("year", "y", "x")
    y = ndvi.values.astype(float)
    windows = (
        [(12, 0)]
        if choice.window == "year"
        else [(m, o) for o in range(MAX_OFFSET + 1) for m in range(MAX_MONTHS, 0, -1)]
    )
    best, tried = None, []
    for months, offset in windows:
        x = yearly_rain(monthly, months, offset).reindex(year=ndvi.year).values
        if choice.fit == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.where(x > 0, np.log(np.where(x > 0, x, 1.0)), np.nan)
        tried.append(x)
        fit = _least_squares(y, x)
        # Rising with rain ranks above any fall; then the larger R². A cell with no
        # fit ranks last, and a later window must beat the kept one to replace it.
        rank = np.where(np.isfinite(fit["r2"]), fit["r2"] + 2.0 * (fit["slope"] > 0), -np.inf)
        fit["months"] = np.full(rank.shape, months)
        fit["offset"] = np.full(rank.shape, offset)
        if best is None:
            best, best_rank = fit, rank
            continue
        better = rank > best_rank
        for key, value in fit.items():
            best[key] = np.where(better if value.ndim == 2 else better[None], value, best[key])
        best_rank = np.where(better, rank, best_rank)

    if len(windows) > 1:
        best["p"] = _search_p(y, np.stack(tried), best["r2"])
    significant = best["p"] < alpha
    status = np.where(significant & (best["slope"] > 0), FITS, np.where(significant, FALLS, NO_FIT))
    residuals = np.where((status == FITS)[None], best["residuals"], np.nan)

    def cells(values, dtype=float):
        return xr.DataArray(
            values.astype(dtype), dims=("y", "x"), coords={"y": ndvi.y, "x": ndvi.x}
        )

    return RainFit(
        residuals=xr.DataArray(residuals, dims=ndvi.dims, coords=ndvi.coords),
        status=cells(status, int),
        slope=cells(best["slope"]),
        p=cells(best["p"]),
        r2=cells(best["r2"]),
        months=cells(best["months"], int),
        offset=cells(best["offset"], int),
    )


def check_cells(yearly: xr.DataArray, monthly: xr.DataArray) -> None:
    """Raises ValueError if the rain (monthly) is not on the NDVI's cells (yearly)."""
    for axis in ("y", "x"):
        if yearly[axis].size != monthly[axis].size or not np.allclose(
            yearly[axis].values, monthly[axis].values
        ):
            raise ValueError(
                "the rain is not on the NDVI's cells: read it onto the Landsat download's "
                "0.1° cells first (core/imagery/chirps.py)"
            )


def residual_years(
    yearly: xr.DataArray,
    monthly: xr.DataArray,
    choice: RainChoice = RainChoice(),
    alpha: float = ALPHA,
) -> tuple[xr.DataArray, xr.DataArray]:
    """The Landsat download's yearly NDVI (correction, year, y, x) as RESTREND
    residuals, each correction fitted on its own, with each correction's status
    (correction, y, x). The attrs are kept, with how the residuals were made
    under "restrend". Raises ValueError if monthly is not on the NDVI's cells."""
    check_cells(yearly, monthly)
    monthly = monthly.assign_coords(y=yearly.y, x=yearly.x)
    fits = {
        c: rain_fit(yearly.sel(correction=c, drop=True), monthly, choice, alpha)
        for c in yearly.correction.values.tolist()
    }
    corrections = pd.Index(list(fits), name="correction")
    residuals = xr.concat([f.residuals for f in fits.values()], dim=corrections)
    residuals = residuals.transpose(*yearly.dims)
    residuals.attrs = dict(yearly.attrs, restrend=choice.describe(alpha))
    status = xr.concat([f.status for f in fits.values()], dim=corrections)
    return residuals, status


def trend_without_rain(
    trend: TrendResult,
    monthly: xr.DataArray,
    choice: RainChoice = RainChoice(),
    alpha: float = ALPHA,
) -> TrendResult:
    """The Landsat trend with the rain taken out: each year's NDVI becomes
    RESTREND's residuals, and the slope their least-squares trend under the
    trend's own correction. Raises ValueError for a trend without each year's NDVI,
    or rain not on its cells."""
    if trend.yearly is None:
        raise ValueError(
            "taking the rain out reads each year's NDVI, which this Landsat download has "
            "not kept: run python scripts/ingest/download_landsat.py again"
        )
    residuals, _ = residual_years(trend.yearly, monthly, choice, alpha)
    own = residuals.sel(correction=trend.yearly.attrs.get("harmonize"), drop=True)
    return TrendResult(slope=ols_slope(own.rename(year="time")), yearly=residuals)


def _search_p(y: np.ndarray, tried: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Each cell's p for a window kept from many (the module's notes): y (year, y, x),
    tried every window's rain (window, year, y, x), r2 the kept window's. The
    shuffles depend only on how many years the cell has, never on its neighbours."""
    p = np.full(r2.shape, np.nan)
    orders: dict[int, np.ndarray] = {}
    for cell in zip(*np.nonzero(np.isfinite(r2))):
        seen = np.isfinite(y[(slice(None), *cell)])
        values = y[(slice(None), *cell)][seen]
        n = values.size
        if n not in orders:
            rng = np.random.default_rng(n)
            orders[n] = np.array([rng.permutation(n) for _ in range(SHUFFLES)]).T
        shuffled = (values - values.mean())[orders[n]]
        x = tried[(slice(None), slice(None), *cell)][:, seen]
        # A window may lack some years' rain, so each has its own years (has).
        has = np.isfinite(x).astype(float)
        years = has.sum(axis=1)
        x = np.where(has > 0, x, 0.0)
        kept = years >= MIN_FIT_YEARS
        x, has, years = x[kept], has[kept], years[kept]
        dx = np.where(has > 0, x - (x.sum(axis=1) / years)[:, None], 0.0)
        sxx = (dx * dx).sum(axis=1)
        varies = sxx > 0
        dx, has, years, sxx = dx[varies], has[varies], years[varies], sxx[varies]
        syy = has @ shuffled**2 - (has @ shuffled) ** 2 / years[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            closest = np.where(syy > 1e-15, (dx @ shuffled) ** 2 / (sxx[:, None] * syy), 0.0)
        p[cell] = (1 + (closest.max(axis=0) >= r2[cell] - 1e-12).sum()) / (SHUFFLES + 1)
    return p


def _least_squares(y: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    """Each cell's least-squares line of y on x (year, cell...) over the years both
    have: slope, its two-sided p, R² and the residuals (NaN where a year lacks
    either). A cell with fewer than MIN_FIT_YEARS such years, or whose x does not
    vary, has none."""
    both = np.isfinite(y) & np.isfinite(x)
    n = both.sum(axis=0)
    xs, ys = np.where(both, x, np.nan), np.where(both, y, np.nan)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        dx = xs - np.nanmean(xs, axis=0)
        dy = ys - np.nanmean(ys, axis=0)
        sxx = np.nansum(dx * dx, axis=0)
        syy = np.nansum(dy * dy, axis=0)
        valid = (n >= MIN_FIT_YEARS) & (sxx > 0)
        slope = np.where(valid, np.nansum(dx * dy, axis=0) / sxx, np.nan)
        residuals = dy - slope * dx
        sse = np.nansum(residuals * residuals, axis=0)
        t = slope / np.sqrt(sse / (n - 2) / sxx)
        p = np.where(
            valid, two_sided_p(np.where(valid, t, np.nan), np.where(valid, n - 2, 0)), np.nan
        )
        r2 = np.where(valid & (syy > 0), 1 - sse / syy, np.nan)
    residuals = np.where(valid[None], residuals, np.nan)
    return {"slope": slope, "p": p, "r2": r2, "residuals": residuals}
