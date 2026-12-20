"""
Sample Times from the Device Clock
==================================

Pure numpy helpers that give every sample a time on the headband's own clock,
from the per-subpacket device stamps (``device_time_ns`` in
:func:`OpenMuse.decode.parse_message`, new firmware only).

The device stamps each subpacket when it is complete, so a stamp is the time
of the subpacket's *last* sample. Stamps sit on a coarse grid and jitter by up
to half a subpacket, while the samples themselves come from a steady ADC
clock. The functions below therefore:

1. split a stream into gap-free "runs" (:func:`split_runs`), and
2. fit sample times smoothly to the stamps within each run
   (:func:`place_samples`).

All times are integer nanoseconds on the device clock. The device clock is
not the host clock: it may be set to wall time, or it may be far off (one
fixture is about 408 days behind). Mapping it to UTC or LSL time is left to
the caller.

:class:`LiveRunPlacer` is the streaming counterpart: it sees one subpacket at
a time and cannot fit a whole run, so it tracks the sampling period from the
stamps seen so far.

Ported from the sleep_analyzer timing module (same author).
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

# A stamp step that differs from the subpacket period by more than
# (MAX_STEP - 1) periods, forward or backward, starts a new run.
MAX_STEP = 2.5


@dataclass
class Placement:
    """Result of :func:`place_samples`."""

    t_ns: np.ndarray  # (n_subpackets * n_per,) time of every sample, int64 ns
    run: np.ndarray  # (n_subpackets,) run number of every subpacket
    keep: np.ndarray  # (n_subpackets * n_per,) False = out of order, drop it
    run_rate_hz: np.ndarray  # fitted sampling rate of each run (NaN if too short)

    @property
    def n_runs(self) -> int:
        return int(self.run[-1]) + 1 if len(self.run) else 0


def split_runs(
    stamp_ns: np.ndarray,
    sub_index: np.ndarray,
    period_ns: float,
    max_step: float = MAX_STEP,
) -> np.ndarray:
    """
    Run number per subpacket.

    A new run starts where the device subpacket counter is not consecutive
    (subpackets lost over BLE, or a device restart) or where the stamp step
    differs from the nominal subpacket period by more than ``max_step - 1``
    periods, forward or backward. Smaller deviations are stamp jitter and
    stay inside the run. The counter is 8-bit, so it is compared modulo 256.

    A forward step of about two periods with a consecutive counter is *not*
    a break: the device advances stamps by the nominal period and, when a
    sensor really runs slower than nominal (the IMU: about 50.9 Hz, not 52),
    jumps one whole period every few seconds to catch up. No samples are
    missing there (the signal is continuous across the jump), so the fit in
    :func:`place_samples` smooths through it.
    """
    n = len(stamp_ns)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    d_idx = np.diff(np.asarray(sub_index, dtype=np.int64)) % 256
    d_t = np.diff(np.asarray(stamp_ns, dtype=np.int64))
    brk = (d_idx != 1) | (np.abs(d_t - period_ns) > (max_step - 1) * period_ns)
    return np.r_[0, np.cumsum(brk)].astype(np.int64)


def place_samples(
    stamp_ns: np.ndarray,
    sub_index: np.ndarray,
    n_per: int,
    fs_nominal: float,
    chunk_s: float = 30.0,
) -> Placement:
    """
    Give every sample a time on the device clock.

    ``stamp_ns`` and ``sub_index`` describe subpackets of one sensor TAG in
    time order, each carrying ``n_per`` samples. The stamp is taken as the
    time of the subpacket's *last* sample. Stamps are quantised and jitter by
    up to half a subpacket, while the samples come from a steady ADC clock.
    So within a run (see :func:`split_runs`) the sample times are a smooth
    fit to the stamps:

    * a least-squares line of stamp against sample number, slope free (the
      true sampling rate differs from nominal), then
    * a slowly varying correction: the median residual in ~``chunk_s``
      chunks, linearly interpolated, which follows clock-rate wander.

    Runs too short for a slope (fewer than 8 subpackets or under 5 s) use the
    median slope of the long runs (the nominal rate if there are none).
    Sample times never use the host receive time, so BLE delivery jitter does
    not enter.

    ``keep`` marks samples that are not later than every sample before them
    (a run that starts before the previous one ended); drop those to keep
    the times strictly increasing.
    """
    stamp_ns = np.asarray(stamp_ns, dtype=np.int64)
    n_sub = len(stamp_ns)
    nominal_ns = 1e9 / fs_nominal
    run = split_runs(stamp_ns, sub_index, n_per * nominal_ns)
    t = np.empty(n_sub * n_per, dtype=np.int64)
    if n_sub == 0:
        return Placement(t, run, np.zeros(0, dtype=bool), np.zeros(0))

    starts = np.flatnonzero(np.r_[True, run[1:] != run[:-1]])
    ends = np.r_[starts[1:], n_sub]
    n_runs = len(starts)
    slope = np.full(n_runs, np.nan)

    def last_sample_no(k: int) -> np.ndarray:
        return n_per * (np.arange(k, dtype=np.float64) + 1) - 1

    # Pass 1: slope of every run long enough to have one.
    for r, (a, b) in enumerate(zip(starts, ends)):
        k = b - a
        if k >= 8 and stamp_ns[b - 1] - stamp_ns[a] >= 5e9:
            y = (stamp_ns[a:b] - stamp_ns[a]).astype(np.float64)
            slope[r] = np.polyfit(last_sample_no(k), y, 1)[0]
    default = float(np.nanmedian(slope)) if np.isfinite(slope).any() else nominal_ns

    # Pass 2: place the samples.
    for r, (a, b) in enumerate(zip(starts, ends)):
        k = b - a
        s = last_sample_no(k)
        y = (stamp_ns[a:b] - stamp_ns[a]).astype(np.float64)
        per = slope[r] if np.isfinite(slope[r]) else default
        res = y - per * s
        base = float(np.median(res))
        res -= base
        q = np.arange(k * n_per, dtype=np.float64)
        fit = base + per * q
        chunk = max(8, int(round(chunk_s * 1e9 / (per * n_per))))
        if np.isfinite(slope[r]) and k >= 2 * chunk:
            parts = np.array_split(np.arange(k), k // chunk)
            centres = np.array([s[p].mean() for p in parts])
            med = np.array([np.median(res[p]) for p in parts])
            fit += np.interp(q, centres, med)
        t[a * n_per : b * n_per] = stamp_ns[a] + np.rint(fit).astype(np.int64)

    # Samples must be strictly increasing across runs too.
    keep = np.ones(len(t), dtype=bool)
    keep[1:] = t[1:] > np.maximum.accumulate(t)[:-1]
    return Placement(t, run, keep, 1e9 / slope)


class LiveRunPlacer:
    """
    Online sample times for one sensor TAG, one subpacket at a time.

    The streaming counterpart of :func:`place_samples`. Within a run each
    sample follows the previous one by ``period``: the mean stamp step per
    sample over the last ``window_s`` seconds of stamps (once they span
    ``min_span_s``; before that the last run's estimate, or the nominal
    period), which follows the true sampling rate rather than the nominal
    one. After each subpacket the next sample time is pulled towards the
    stamp by ``gain`` times the stamp's residual (the stamp is the time of
    the subpacket's last sample), so stamp jitter of up to half a subpacket
    is smoothed out while slow clock wander is followed.

    A run ends where :func:`split_runs` would end one: the subpacket counter
    is not consecutive, or the stamp step is off by more than
    ``MAX_STEP - 1`` periods. The next run starts from its own first stamp,
    so a BLE gap appears as a gap of the length the device clock measured.

    Subpackets stamped at or before the last accepted one (a repeat, or a
    late leftover from before a gap) are refused: :meth:`place` returns None
    and ``n_refused`` counts them. Returned times are strictly increasing.
    """

    def __init__(
        self,
        n_per: int,
        fs_nominal: float,
        window_s: float = 30.0,
        min_span_s: float = 1.0,
        gain: float = 0.05,
    ):
        self.n_per = int(n_per)
        self.nominal_ns = 1e9 / fs_nominal
        self.window_ns = window_s * 1e9
        self.min_span_ns = min_span_s * 1e9
        self.gain = gain
        self.n_runs = 0
        self.n_refused = 0
        self._last_stamp: Optional[int] = None
        self._last_index: Optional[int] = None
        self._last_t: Optional[float] = None
        self._next = 0.0  # time of the next sample of the current run, ns
        self._fallback_ns = self.nominal_ns  # period used before a run is long
        self._history: deque = deque()  # (stamp_ns, samples so far) in this run

    @property
    def period_ns(self) -> float:
        """Current estimate of the sample period (ns)."""
        if len(self._history) >= 2:
            (t0, j0), (t1, j1) = self._history[0], self._history[-1]
            if t1 - t0 >= self.min_span_ns and j1 > j0:
                return (t1 - t0) / (j1 - j0)
        return self._fallback_ns

    def place(self, stamp_ns: int, sub_index: int) -> Optional[np.ndarray]:
        """Sample times (float64 ns, device clock) of one subpacket, or None."""
        stamp_ns = int(stamp_ns)
        if self._last_stamp is not None and stamp_ns <= self._last_stamp:
            self.n_refused += 1
            return None

        period = self.period_ns
        new_run = self._last_stamp is None
        if not new_run:
            sub_period = self.n_per * period
            step = stamp_ns - self._last_stamp
            consecutive = (int(sub_index) - self._last_index) % 256 == 1
            new_run = (
                not consecutive
                or abs(step - sub_period) > (MAX_STEP - 1) * sub_period
            )
        if new_run:
            self._fallback_ns = period  # carry the tracked rate over
            self.n_runs += 1
            self._history.clear()
            self._next = stamp_ns - (self.n_per - 1) * period
            samples = 0
        else:
            samples = self._history[-1][1]

        t = self._next + np.arange(self.n_per, dtype=np.float64) * period
        if self._last_t is not None and t[0] <= self._last_t:
            # A run that starts before the last one ended: shift it later
            # rather than reorder samples.
            t += self._last_t - t[0] + 1.0
        residual = stamp_ns - t[-1]
        self._next = t[-1] + period + self.gain * residual

        self._history.append((stamp_ns, samples + self.n_per))
        while (
            len(self._history) > 2
            and self._history[-1][0] - self._history[0][0] > self.window_ns
        ):
            self._history.popleft()
        self._last_stamp = stamp_ns
        self._last_index = int(sub_index)
        self._last_t = float(t[-1])
        return t
