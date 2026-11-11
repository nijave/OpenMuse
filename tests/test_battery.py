"""Tests for the voltage-based battery time-left estimate (OpenMuse.battery)."""

import json
import math
import os
import tempfile
import unittest

import numpy as np

from OpenMuse.battery import (
    RUNDOWN_HOURS_LEFT,
    RUNDOWN_VOLTAGE_MV,
    BatteryEstimator,
    battery_status_fields,
    hours_remaining,
)
from OpenMuse.decode import BATTERY_CHANNELS, _decode_battery_data
from OpenMuse.status import StatusWriter


def battery_row(voltage_mv, current_ma=-12.0, percent=50.0, tte_s=3600.0,
                ttf_s=float("nan")):
    """One decoded battery record (BATTERY_CHANNELS order, no time column)."""
    row = np.full(len(BATTERY_CHANNELS), np.nan, dtype=np.float32)
    row[BATTERY_CHANNELS.index("BATTERY_PERCENT")] = percent
    row[BATTERY_CHANNELS.index("TIME_TO_EMPTY_S")] = tte_s
    row[BATTERY_CHANNELS.index("TIME_TO_FULL_S")] = ttf_s
    row[BATTERY_CHANNELS.index("VOLTAGE_MV")] = voltage_mv
    row[BATTERY_CHANNELS.index("CURRENT_MA")] = current_ma
    return row.reshape(1, -1)


class TableTests(unittest.TestCase):
    def test_table_shape_and_monotonic(self):
        self.assertEqual(len(RUNDOWN_VOLTAGE_MV), len(RUNDOWN_HOURS_LEFT))
        self.assertGreaterEqual(len(RUNDOWN_VOLTAGE_MV), 10)
        for a, b in zip(RUNDOWN_VOLTAGE_MV, RUNDOWN_VOLTAGE_MV[1:]):
            self.assertLess(a, b)
        for a, b in zip(RUNDOWN_HOURS_LEFT, RUNDOWN_HOURS_LEFT[1:]):
            self.assertLess(a, b)

    def test_table_points_exact(self):
        for v, h in zip(RUNDOWN_VOLTAGE_MV, RUNDOWN_HOURS_LEFT):
            self.assertAlmostEqual(hours_remaining(v), h)

    def test_linear_interpolation_between_points(self):
        # Midway between 3500 mV (1.84 h) and 3550 mV (2.76 h).
        self.assertAlmostEqual(hours_remaining(3525), (1.84 + 2.76) / 2)
        # A quarter of the way from 3600 mV (4.10 h) to 3650 mV (6.00 h).
        self.assertAlmostEqual(hours_remaining(3612.5), 4.10 + 0.25 * 1.90)

    def test_clamped_outside_table(self):
        self.assertEqual(hours_remaining(2900), 0.0)
        self.assertEqual(hours_remaining(4300), RUNDOWN_HOURS_LEFT[-1])

    def test_missing_voltage(self):
        self.assertIsNone(hours_remaining(None))
        self.assertIsNone(hours_remaining(float("nan")))

    def test_matches_measured_rundown_checkpoints(self):
        # Spot values measured on the 2026-11-11 run-down (KB note): 3.60 V
        # about 4.2 h, 3.50 V about 1.9 h, 3.40 V about 37 min.
        self.assertAlmostEqual(hours_remaining(3600), 4.2, delta=0.15)
        self.assertAlmostEqual(hours_remaining(3500), 1.9, delta=0.15)
        self.assertAlmostEqual(hours_remaining(3400), 37 / 60, delta=0.1)


class EstimatorTests(unittest.TestCase):
    def test_empty(self):
        est = BatteryEstimator()
        self.assertIsNone(est.voltage_mv)
        self.assertIsNone(est.hours_remaining())
        self.assertFalse(est.charging)

    def test_median_rejects_load_sag(self):
        est = BatteryEstimator(window_s=300)
        for i in range(60):
            # A short sag of 80 mV on every fifth record.
            v = 3520.0 if i % 5 == 0 else 3600.0
            est.add(i * 5.0, v, current_ma=-12.0)
        self.assertEqual(est.voltage_mv, 3600.0)
        self.assertAlmostEqual(est.hours_remaining(), 4.10)

    def test_window_drops_old_samples(self):
        est = BatteryEstimator(window_s=300, gap_s=60)
        for t in range(0, 300, 5):
            est.add(float(t), 3700.0, current_ma=-12.0)
        for t in range(300, 700, 5):
            est.add(float(t), 3600.0, current_ma=-12.0)
        self.assertEqual(est.voltage_mv, 3600.0)

    def test_gap_restarts_window(self):
        # Before the charger: 3940 mV. The headband sends nothing while it
        # charges (25 min gap), then reports 4160 mV.
        est = BatteryEstimator(window_s=300, gap_s=60)
        for t in range(0, 300, 5):
            est.add(float(t), 3940.0, current_ma=-12.0)
        est.add(300.0 + 1500.0, 4160.0, current_ma=-6.0)
        self.assertEqual(est.voltage_mv, 4160.0)
        self.assertAlmostEqual(est.hours_remaining(), RUNDOWN_HOURS_LEFT[-1])

    def test_positive_current_is_charging(self):
        est = BatteryEstimator()
        est.add(0.0, 3900.0, current_ma=-12.0)
        self.assertIsNotNone(est.hours_remaining())
        est.add(5.0, 3905.0, current_ma=45.0)
        self.assertTrue(est.charging)
        self.assertIsNone(est.hours_remaining())
        # Back to discharging: the estimate returns.
        est.add(10.0, 3900.0, current_ma=-10.0)
        self.assertFalse(est.charging)
        self.assertIsNotNone(est.hours_remaining())

    def test_time_to_full_is_charging(self):
        est = BatteryEstimator()
        est.add(0.0, 3900.0, current_ma=-1.0, time_to_full_s=1800.0)
        self.assertTrue(est.charging)
        self.assertIsNone(est.hours_remaining())
        est.add(5.0, 3900.0, current_ma=-1.0, time_to_full_s=float("nan"))
        self.assertIsNotNone(est.hours_remaining())

    def test_rising_voltage_is_charging(self):
        est = BatteryEstimator(window_s=300, rise_mv=5, rise_edge_s=60)
        for i, t in enumerate(range(0, 300, 5)):
            est.add(float(t), 3800.0 + i * 0.5, current_ma=-1.0)
        self.assertTrue(est.charging)
        self.assertIsNone(est.hours_remaining())

    def test_falling_voltage_is_not_charging(self):
        est = BatteryEstimator(window_s=300, rise_mv=5, rise_edge_s=60)
        for i, t in enumerate(range(0, 300, 5)):
            est.add(float(t), 3800.0 - i * 0.5 + (i % 3), current_ma=-12.0)
        self.assertFalse(est.charging)
        self.assertIsNotNone(est.hours_remaining())

    def test_rise_needs_filled_window(self):
        est = BatteryEstimator(window_s=300, rise_mv=5, rise_edge_s=60)
        est.add(0.0, 3800.0, current_ma=-12.0)
        est.add(10.0, 3820.0, current_ma=-12.0)
        self.assertFalse(est.charging)

    def test_nan_voltage_ignored(self):
        est = BatteryEstimator()
        est.add(0.0, 3600.0, current_ma=-12.0)
        est.add(1.0, float("nan"), current_ma=-12.0)
        self.assertEqual(est.voltage_mv, 3600.0)


class StatusFieldTests(unittest.TestCase):
    def test_fields_from_records(self):
        est = BatteryEstimator()
        rows = np.vstack([battery_row(3601.0), battery_row(3599.0),
                          battery_row(3600.0, current_ma=-11.5, percent=1.0,
                                      tte_s=0.0)])
        fields = battery_status_fields(est, rows, now=100.0)
        self.assertEqual(set(fields), {
            "battery_percent", "battery_time_to_empty_s", "battery_voltage_mv",
            "battery_current_ma", "battery_time_remaining_h",
        })
        self.assertEqual(fields["battery_percent"], 1.0)
        self.assertEqual(fields["battery_time_to_empty_s"], 0.0)
        self.assertEqual(fields["battery_voltage_mv"], 3600.0)
        self.assertEqual(fields["battery_current_ma"], -11.5)
        # The gauge says 1 %, the voltage says about four hours.
        self.assertEqual(fields["battery_time_remaining_h"], 4.10)

    def test_charging_record_gives_none(self):
        est = BatteryEstimator()
        fields = battery_status_fields(
            est, battery_row(4000.0, current_ma=60.0), now=0.0)
        self.assertIsNone(fields["battery_time_remaining_h"])
        self.assertEqual(fields["battery_voltage_mv"], 4000.0)
        self.assertEqual(fields["battery_current_ma"], 60.0)

    def test_from_raw_packet_body(self):
        # 20-byte body: 50 %, 3600 mV, -12.5 mA, not charging (0xFFFF).
        raw = [0] * 10
        raw[0] = 50 * 256
        raw[4] = 0xFFFF
        raw[7] = int(3600 / 0.078125)
        raw[8] = (-80) & 0xFFFF  # -80 * 0.15625 = -12.5 mA
        body = b"".join(r.to_bytes(2, "little") for r in raw)
        rows = _decode_battery_data(body, 0x88)
        fields = battery_status_fields(BatteryEstimator(), rows, now=0.0)
        self.assertEqual(fields["battery_voltage_mv"], 3600.0)
        self.assertEqual(fields["battery_current_ma"], -12.5)
        self.assertEqual(fields["battery_percent"], 50.0)
        self.assertEqual(fields["battery_time_remaining_h"], 4.10)

    def test_written_to_status_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "status.json")
            writer = StatusWriter(path, address="00:55:DA:B9:FA:20")
            writer.update(**battery_status_fields(
                BatteryEstimator(), battery_row(3818.0, current_ma=-9.0),
                now=0.0))
            writer.write()
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        self.assertEqual(data["battery_voltage_mv"], 3818.0)
        self.assertEqual(data["battery_current_ma"], -9.0)
        self.assertTrue(math.isclose(data["battery_time_remaining_h"],
                                     round(hours_remaining(3818.0), 2)))
        self.assertEqual(data["battery_percent"], 50.0)


if __name__ == "__main__":
    unittest.main()
