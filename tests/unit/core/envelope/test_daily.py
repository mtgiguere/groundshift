"""The monthly-to-daily interpolation (core/envelope/daily.py)."""

import numpy as np

from groundshift.core.envelope.daily import MID_MONTH, pseudo_daily
from groundshift.core.envelope.et0 import MID_MONTH_DAY

_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def test_each_month_has_its_value_on_its_15th():
    # February's node was day 44 (the 14th), so Feb 15 read past it toward March.
    fifteenths = np.cumsum((0, *_DAYS_IN_MONTH[:-1])) + 14  # 0-based
    days = pseudo_daily(np.arange(12.0))
    np.testing.assert_array_equal(days[fifteenths], np.arange(12.0))


def test_the_days_are_the_ones_et0_reads_its_months_on():
    # et0 counts days from 1 (FAO-56's J), the daily grid from 0.
    np.testing.assert_array_equal(MID_MONTH, np.array(MID_MONTH_DAY) - 1)
