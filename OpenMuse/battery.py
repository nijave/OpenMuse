"""Rough battery time-remaining estimate from the headband's cell voltage.

The fuel-gauge percentage (BATTERY_PERCENT) counts down too fast: on the
2026-11-11 run-down it read 1 % after 8.5 h with 4+ hours of streaming left.
The cell voltage (VOLTAGE_MV, idx 7 of the battery record) tracks the real
state of charge much better, so the time-remaining estimate here maps a
smoothed voltage to hours through a measured discharge curve.

This is a rough estimate. The table comes from a single discharge of one
headband (firmware 3.1.29, preset p1035 = EEG4 + 4 optics, mean draw about
12 mA, room temperature), so a different preset, load, temperature or an
older cell will shift it. Treat it as "about how long", not a countdown.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left
from collections import deque
from typing import Deque, Optional, Tuple

from .decode import BATTERY_CHANNELS

# Voltage -> hours of streaming left, from one full discharge of one unit on
# 2026-11-11 (full charge at 03:01 UTC, shutdown at 3.02 V at 15:58 UTC,
# 12.95 h, 155.5 mAh by current integration, mean 12.0 mA). Each point is the
# time left when the 5-minute median voltage first fell to that level; use
# it with the same smoothing (BatteryEstimator). In-sample error over the run
# is under 7 minutes; out-of-sample accuracy is unknown. The curve is flat
# from 3.65 V to 3.50 V and falls off fast below 3.45 V. Ascending voltage.
RUNDOWN_VOLTAGE_MV: Tuple[float, ...] = (
    3050, 3100, 3200, 3300, 3400, 3450, 3500, 3550,
    3600, 3650, 3700, 3800, 3900, 4000, 4100, 4150,
)
RUNDOWN_HOURS_LEFT: Tuple[float, ...] = (
    0.00, 0.01, 0.11, 0.27, 0.57, 1.06, 1.84, 2.76,
    4.10, 6.00, 7.21, 8.67, 10.02, 11.31, 12.52, 12.93,
)


def hours_remaining(voltage_mv: float) -> Optional[float]:
    """Linear interpolation in the run-down table, clamped at both ends.

    Returns None for a missing or non-finite voltage.
    """
    if voltage_mv is None or voltage_mv != voltage_mv:  # None or NaN
        return None
    xs, ys = RUNDOWN_VOLTAGE_MV, RUNDOWN_HOURS_LEFT
    if voltage_mv <= xs[0]:
        return ys[0]
    if voltage_mv >= xs[-1]:
        return ys[-1]
    i = bisect_left(xs, voltage_mv)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (y1 - y0) * (voltage_mv - x0) / (x1 - x0)


class BatteryEstimator:
    """Smooth the battery voltage and turn it into a time-left estimate.

    Feed every battery record with `add()`. The voltage is the median over
    the last `window_s` seconds, which removes the sag under short load
    peaks. The window restarts after a gap longer than `gap_s` (a reconnect,
    or the charger period: the headband sends no data while it charges, so
    old pre-charge readings must not mix with the new ones).

    `hours_remaining()` returns None while the headband looks like it is
    charging. Three signs count as charging: a positive current, a finite
    TIME_TO_FULL_S (the gauge reports 0xFFFF, decoded as NaN, when it is not
    charging), or a voltage that rose by `rise_mv` or more across the window.
    On the 2026-11-11 capture none of these occurred: the headband sent no
    battery records at all during the 25 minutes on the charger, the current
    stayed negative and TIME_TO_FULL_S stayed NaN. The checks are cheap
    insurance for firmware that does report while charging. The largest
    rise across a 5-minute window during that discharge was 0 mV, so 5 mV
    leaves margin above the noise.
    """

    def __init__(
        self,
        window_s: float = 300.0,
        gap_s: float = 60.0,
        rise_mv: float = 5.0,
        rise_edge_s: float = 60.0,
    ):
        self.window_s = float(window_s)
        self.gap_s = float(gap_s)
        self.rise_mv = float(rise_mv)
        self.rise_edge_s = float(rise_edge_s)
        self._samples: Deque[Tuple[float, float]] = deque()
        self._charging_flag = False

    def reset(self) -> None:
        self._samples.clear()
        self._charging_flag = False

    def add(
        self,
        t: float,
        voltage_mv: float,
        current_ma: Optional[float] = None,
        time_to_full_s: Optional[float] = None,
    ) -> None:
        """Add one battery record received at time `t` (seconds, monotonic)."""
        if self._samples and t - self._samples[-1][0] > self.gap_s:
            self.reset()
        self._charging_flag = (
            current_ma is not None and current_ma == current_ma and current_ma > 0
        ) or (time_to_full_s is not None and time_to_full_s == time_to_full_s)
        if voltage_mv is None or voltage_mv != voltage_mv:
            return
        self._samples.append((float(t), float(voltage_mv)))
        while self._samples and self._samples[0][0] < t - self.window_s:
            self._samples.popleft()

    @property
    def voltage_mv(self) -> Optional[float]:
        """Median voltage over the window, or None before the first record."""
        if not self._samples:
            return None
        return statistics.median(v for _, v in self._samples)

    @property
    def charging(self) -> bool:
        return self._charging_flag or self._voltage_rising()

    def _voltage_rising(self) -> bool:
        # Compare the medians of the oldest and newest `rise_edge_s` of the
        # window; needs the window mostly filled to say anything.
        if len(self._samples) < 2:
            return False
        t_first, t_last = self._samples[0][0], self._samples[-1][0]
        if t_last - t_first < self.window_s - self.rise_edge_s:
            return False
        old = [v for t, v in self._samples if t <= t_first + self.rise_edge_s]
        new = [v for t, v in self._samples if t >= t_last - self.rise_edge_s]
        return statistics.median(new) - statistics.median(old) >= self.rise_mv

    def hours_remaining(self) -> Optional[float]:
        """Rough hours of streaming left, or None (no data, or charging)."""
        if self.charging:
            return None
        return hours_remaining(self.voltage_mv)


def _finite_or_none(value) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def battery_status_fields(estimator: BatteryEstimator, rows, now: float) -> dict:
    """Feed battery records to `estimator` and return the status-file fields.

    `rows` is a 2D array of battery records with one column per
    BATTERY_CHANNELS entry (the time column already removed); all rows are
    stamped with the host time `now`. Returns the latest reading for
    battery_percent, battery_time_to_empty_s, battery_voltage_mv and
    battery_current_ma, plus the smoothed-voltage estimate
    battery_time_remaining_h (None while charging).
    """
    idx = {name: BATTERY_CHANNELS.index(name) for name in (
        "BATTERY_PERCENT", "TIME_TO_EMPTY_S", "TIME_TO_FULL_S",
        "VOLTAGE_MV", "CURRENT_MA",
    )}
    for row in rows:
        estimator.add(
            now,
            float(row[idx["VOLTAGE_MV"]]),
            current_ma=float(row[idx["CURRENT_MA"]]),
            time_to_full_s=float(row[idx["TIME_TO_FULL_S"]]),
        )
    last = rows[-1]
    hours = estimator.hours_remaining()
    return {
        "battery_percent": float(last[idx["BATTERY_PERCENT"]]),
        "battery_time_to_empty_s": float(last[idx["TIME_TO_EMPTY_S"]]),
        "battery_voltage_mv": _finite_or_none(last[idx["VOLTAGE_MV"]]),
        "battery_current_ma": _finite_or_none(last[idx["CURRENT_MA"]]),
        "battery_time_remaining_h": None if hours is None else round(hours, 2),
    }
