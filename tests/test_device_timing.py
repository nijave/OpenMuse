"""Sample times from the device clock: decode_rawdata(timestamps="device").

Covers the helpers in OpenMuse.device_timing (split_runs, place_samples,
LiveRunPlacer), the offline mode of decode_rawdata on new- and old-firmware
fixtures, and the opt-in live path in stream.py (_decode_device_time).
"""

import os
import unittest
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from OpenMuse.decode import (
    DEVICE_COARSE_UNIT_NS,
    DEVICE_FINE_UNIT_NS,
    SENSORS,
    decode_rawdata,
    parse_message,
)
from OpenMuse.device_timing import LiveRunPlacer, place_samples, split_runs

TEST_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")
UUID = "273e0013-4c4d-454d-96be-f03bac821358"
STREAMS = ("EEG", "ACCGYRO", "OPTICS", "DRL")  # BATTERY: one sample per stamp


def read_lines(name):
    with open(os.path.join(TEST_DATA, name), "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def decode_quietly(lines, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return decode_rawdata(lines, **kwargs)


def stream_subpackets(lines, sensor_type):
    return [s for line in lines for s in parse_message(line)[sensor_type]]


def packet(counter, stamp_ns, tag, index, body):
    """One packet with only a primary subpacket, stamped at stamp_ns."""
    coarse, rest = divmod(stamp_ns, DEVICE_COARSE_UNIT_NS)
    fine = rest // DEVICE_FINE_UNIT_NS
    header = bytearray(14)
    header[0] = 14 + len(body)
    header[1:3] = counter.to_bytes(2, "little")
    header[3:9] = coarse.to_bytes(6, "little")
    header[9] = tag
    header[10] = index
    header[11:14] = fine.to_bytes(3, "little", signed=True)
    return bytes(header) + body


def message(payload, ts="2026-01-01T00:00:00+00:00"):
    return f"{ts}\t{UUID}\t{payload.hex()}"


class TestSplitRuns(unittest.TestCase):
    PERIOD = 15_625_000  # one EEG4 subpacket: 4 samples at 256 Hz

    def stamps(self, steps):
        return np.r_[0, np.cumsum(np.asarray(steps) * self.PERIOD)].astype(np.int64)

    def test_consecutive_is_one_run(self):
        run = split_runs(self.stamps([1] * 9), np.arange(10), self.PERIOD)
        np.testing.assert_array_equal(run, np.zeros(10))

    def test_index_skip_splits(self):
        # Three subpackets lost: index jumps by 4, the stamp by 4 periods.
        index = np.r_[0:5, 8:13]
        run = split_runs(self.stamps([1, 1, 1, 1, 4, 1, 1, 1, 1]), index, self.PERIOD)
        np.testing.assert_array_equal(run, [0] * 5 + [1] * 5)

    def test_stamp_jump_splits(self):
        # Consecutive index but 256 subpackets missing (the 8-bit index came
        # round to the next value): only the stamp shows the gap.
        run = split_runs(self.stamps([1, 1, 257, 1]), np.arange(5), self.PERIOD)
        np.testing.assert_array_equal(run, [0, 0, 0, 1, 1])

    def test_backward_stamp_splits(self):
        run = split_runs(self.stamps([1, -3, 1]), np.arange(4), self.PERIOD)
        np.testing.assert_array_equal(run, [0, 0, 1, 1])

    def test_two_period_catch_up_does_not_split(self):
        # The IMU stamps advance by the nominal period and jump one extra
        # period every few seconds to catch up with its slower true rate.
        run = split_runs(self.stamps([1, 1, 2, 1, 1, 2, 1]), np.arange(8), self.PERIOD)
        np.testing.assert_array_equal(run, np.zeros(8))

    def test_index_wrap_does_not_split(self):
        index = np.arange(250, 262) % 256
        run = split_runs(self.stamps([1] * 11), index, self.PERIOD)
        np.testing.assert_array_equal(run, np.zeros(12))


class TestPlaceSamples(unittest.TestCase):
    def test_fits_true_rate_through_jitter(self):
        # IMU-like stream: 3 samples per subpacket, nominal 52 Hz, true 50.9
        # Hz; stamps = true last-sample time, quantised to 1 ms, plus jitter.
        rng = np.random.default_rng(0)
        n_per, true_fs, n_sub = 3, 50.9, 2000
        last = (np.arange(n_sub) * n_per + n_per - 1) / true_fs * 1e9 + 5e9
        stamps = (np.round((last + rng.uniform(-8e6, 8e6, n_sub)) / 1e6) * 1e6).astype(
            np.int64
        )
        placement = place_samples(stamps, np.arange(n_sub) % 256, n_per, 52.0)
        self.assertEqual(placement.n_runs, 1)
        self.assertTrue(placement.keep.all())
        self.assertAlmostEqual(placement.run_rate_hz[0], true_fs, delta=0.01)
        truth = 5e9 + np.arange(n_sub * n_per) / true_fs * 1e9
        self.assertLess(np.abs(placement.t_ns - truth).max(), 3e6)

    def test_gap_and_overlap(self):
        n_per, period = 4, 1e9 / 256
        stamps = np.r_[np.arange(10), np.arange(20, 30)] * n_per * period
        index = np.r_[np.arange(10), np.arange(20, 30)]
        placement = place_samples(stamps.astype(np.int64), index, n_per, 256.0)
        self.assertEqual(placement.n_runs, 2)
        gap = placement.t_ns[40] - placement.t_ns[39]
        self.assertAlmostEqual(gap / 1e9, 41 * period / 1e9, delta=1e-6)


class TestDeviceTimestampsNewFirmware(unittest.TestCase):
    """decode_rawdata(timestamps="device") on new-firmware fixtures."""

    @classmethod
    def setUpClass(cls):
        cls.lines = read_lines("data_new_firmware.txt")
        cls.device = decode_quietly(cls.lines, timestamps="device")
        cls.legacy = decode_rawdata(cls.lines)

    def test_default_is_legacy(self):
        explicit = decode_rawdata(self.lines, timestamps="legacy")
        for sensor_type, frame in self.legacy.items():
            pd.testing.assert_frame_equal(frame, explicit[sensor_type])
            self.assertEqual(frame.attrs, {})

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            decode_rawdata(self.lines[:5], timestamps="host")

    def test_no_warning_and_samples_in_arrival_order(self):
        # Device stamps rise in arrival order in this fixture, so device time
        # keeps the samples in arrival order. (Legacy sorts on pkt_time_raw,
        # which moves some EEG and optics subpackets out of that order.)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            device = decode_rawdata(self.lines, timestamps="device")
        for sensor_type, frame in device.items():
            legacy = self.legacy[sensor_type]
            self.assertEqual(list(frame.columns), list(legacy.columns))
            self.assertEqual(len(frame), len(legacy))
            if len(frame):
                self.assertEqual(frame.attrs, {"timestamps": "device", "n_runs": 1})
                arrival = np.concatenate(
                    [
                        s["data"].reshape(s["n_samples"], -1)
                        for s in stream_subpackets(self.lines, sensor_type)
                    ]
                )
                np.testing.assert_array_equal(frame.iloc[:, 1:].to_numpy(), arrival)

    def test_strictly_increasing_and_evenly_spaced(self):
        for name in ("data_new_firmware.txt", "test_device2.txt"):
            frames = (
                self.device
                if name == "data_new_firmware.txt"
                else decode_quietly(read_lines(name), timestamps="device")
            )
            for sensor_type in STREAMS + ("BATTERY",):
                with self.subTest(fixture=name, stream=sensor_type):
                    t = frames[sensor_type]["time"].to_numpy()
                    dt = np.diff(t)
                    self.assertTrue(np.all(dt > 0))
                    if sensor_type == "BATTERY":
                        continue
                    nominal = 1.0 / SENSORS[
                        stream_subpackets(self.lines[:200], sensor_type)[0]["tag_byte"]
                    ]["rate"]
                    # One run: even spacing at the fitted rate, which is
                    # within 8% of nominal (DRL runs about 7% slow).
                    self.assertLess((dt.max() - dt.min()) / np.median(dt), 0.01)
                    self.assertAlmostEqual(np.median(dt) / nominal, 1.0, delta=0.08)

    def test_time_is_device_clock_seconds(self):
        # data_new_firmware.txt: the headband clock is about 408 days behind
        # the host; the time column is device time, not host time.
        first = stream_subpackets(self.lines[:50], "EEG")[0]
        t0 = self.device["EEG"]["time"].iloc[1]  # last sample of subpacket 0
        self.assertAlmostEqual(t0, first["device_time_ns"] / 1e9, delta=0.01)
        host = pd.Timestamp(first["message_time"]).timestamp()
        self.assertAlmostEqual((host - t0) / 86400, 408, delta=1)

    def test_synthetic_gap_is_kept(self):
        # Drop 50 messages (~1.4 s). Device time shows a gap of the length
        # the device clock measured; legacy time closes it up.
        cut = self.lines[:400] + self.lines[450:]
        device = decode_quietly(cut, timestamps="device")
        legacy = decode_rawdata(cut)
        for sensor_type in STREAMS:
            with self.subTest(stream=sensor_type):
                lost = sum(
                    s["n_samples"]
                    for s in stream_subpackets(self.lines[400:450], sensor_type)
                )
                self.assertGreater(lost, 0)
                t = device[sensor_type]["time"].to_numpy()
                full = self.device[sensor_type]["time"].to_numpy()
                dt = np.diff(t)
                i = int(np.argmax(dt))
                period = np.median(dt)
                self.assertEqual(device[sensor_type].attrs["n_runs"], 2)
                self.assertAlmostEqual(dt[i] / period, lost + 1, delta=0.75)
                # Samples on either side of the gap keep their full-file times.
                np.testing.assert_allclose(t[: i + 1], full[: i + 1], atol=2e-3)
                np.testing.assert_allclose(t[i + 1 :], full[i + 1 + lost :], atol=2e-3)
                # Legacy: no step longer than 1.5 samples, the gap is hidden.
                legacy_dt = np.diff(legacy[sensor_type]["time"].to_numpy())
                self.assertLess(legacy_dt.max(), 1.5 * legacy_dt.min())

    def test_repeated_messages_dropped(self):
        lines = self.lines[:100]
        doubled = lines[:50] + lines[40:50] + lines[50:]
        expected = decode_quietly(lines, timestamps="device")
        with self.assertWarnsRegex(RuntimeWarning, "repeated subpacket"):
            got = decode_rawdata(doubled, timestamps="device")
        for sensor_type in STREAMS:
            pd.testing.assert_frame_equal(got[sensor_type], expected[sensor_type])

    def test_message_order_does_not_matter(self):
        lines = self.lines[:200]
        shuffled = lines[100:] + lines[:100]
        expected = decode_quietly(lines, timestamps="device")
        got = decode_quietly(shuffled, timestamps="device")
        for sensor_type in STREAMS:
            pd.testing.assert_frame_equal(got[sensor_type], expected[sensor_type])


class TestDeviceTimestampsOldFirmware(unittest.TestCase):
    def test_falls_back_to_legacy_with_one_warning(self):
        lines = read_lines("data_p1034.txt")
        legacy = decode_rawdata(lines)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            device = decode_rawdata(lines, timestamps="device")
        messages = [str(w.message) for w in caught if w.category is RuntimeWarning]
        self.assertEqual(len(messages), 1)
        self.assertIn("no device clock stamps", messages[0])
        for sensor_type, frame in legacy.items():
            pd.testing.assert_frame_equal(device[sensor_type], frame)
            if len(frame):
                self.assertEqual(device[sensor_type].attrs, {"timestamps": "legacy"})


class TestDeviceTimestampsMixedWidth(unittest.TestCase):
    """An EEG8 -> EEG4 preset switch inside one EEG stream."""

    def build(self):
        rng = np.random.default_rng(1)
        lines, t = [], 1_700_000_000 * 10**9
        # 50 EEG8 subpackets (2 samples each), then 10 EEG4 (4 samples each);
        # the per-TAG index wraps 255 -> 0 inside the EEG8 block.
        for k in range(50):
            t += 78_125 * DEVICE_FINE_UNIT_NS  # 2 / 256 s
            body = bytes(rng.integers(0, 256, 28, dtype=np.uint8))
            lines.append(message(packet(k, t, 0x12, (230 + k) % 256, body)))
        t += 2_000_000_000  # a 2 s pause at the switch
        for k in range(10):
            t += 156_250 * DEVICE_FINE_UNIT_NS  # 4 / 256 s
            body = bytes(rng.integers(0, 256, 28, dtype=np.uint8))
            lines.append(message(packet(50 + k, t, 0x11, k, body)))
        return lines

    def test_mixed_eeg_stream(self):
        lines = self.build()
        legacy = decode_quietly(lines)["EEG"]
        with self.assertWarnsRegex(RuntimeWarning, "NaN-padded"):
            device = decode_rawdata(lines, timestamps="device")["EEG"]
        self.assertEqual(device.shape, (140, 9))
        self.assertEqual(device.attrs["n_runs"], 2)
        # Same samples in the same order as legacy, EEG4 rows NaN-padded.
        np.testing.assert_array_equal(
            device.iloc[:, 1:].to_numpy(), legacy.iloc[:, 1:].to_numpy()
        )
        self.assertTrue(device.iloc[100:, 5:].isna().all().all())
        t = device["time"].to_numpy()
        dt = np.diff(t)
        self.assertTrue(np.all(dt > 0))
        np.testing.assert_allclose(dt[:99], 1 / 256, atol=1e-6)
        np.testing.assert_allclose(dt[100:], 1 / 256, atol=1e-6)
        # The pause between the blocks is kept: 2 s plus one EEG4 subpacket,
        # less the three EEG4 samples before its stamp.
        self.assertAlmostEqual(dt[99], 2.0 + 1 / 256, delta=1e-6)


class TestLiveRunPlacer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = read_lines("data_new_firmware.txt")

    def place(self, subpackets):
        config = SENSORS[subpackets[0]["tag_byte"]]
        placer = LiveRunPlacer(config["n_samples"], config["rate"])
        times = [placer.place(s["device_time_ns"], s["subpkt_index"]) for s in subpackets]
        return placer, times

    def test_follows_offline_placement_and_keeps_gaps(self):
        cut = self.lines[:400] + self.lines[450:]
        for sensor_type in STREAMS:
            with self.subTest(stream=sensor_type):
                subs = stream_subpackets(cut, sensor_type)
                placer, times = self.place(subs)
                t = np.concatenate(times)
                self.assertEqual(placer.n_runs, 2)
                self.assertTrue(np.all(np.diff(t) > 0))
                offline = decode_quietly(cut, timestamps="device")[sensor_type]
                dt_live = np.diff(t)
                dt_offline = np.diff(offline["time"].to_numpy())
                i = int(np.argmax(dt_offline))
                self.assertEqual(int(np.argmax(dt_live)), i)
                self.assertAlmostEqual(dt_live[i] / 1e9, dt_offline[i], delta=0.02)
                # After the warm-up the live times agree with the offline fit
                # to within about one sample (DRL: 33 ms) or better.
                tail = slice(-len(t) // 4, None)
                diff = t[tail] / 1e9 - offline["time"].to_numpy()[tail]
                self.assertLess(np.abs(diff).max(), 0.035)

    def test_refuses_repeat_and_stale(self):
        placer = LiveRunPlacer(4, 256.0)
        step = 15_625_000
        self.assertIsNotNone(placer.place(10 * step, 1))
        self.assertIsNone(placer.place(10 * step, 1))  # repeat
        self.assertIsNotNone(placer.place(11 * step, 2))
        self.assertIsNone(placer.place(5 * step, 200))  # stale leftover
        self.assertEqual(placer.n_refused, 2)
        self.assertEqual(placer.n_runs, 1)


class TestLiveDecodeDeviceTime(unittest.TestCase):
    """stream._decode_device_time with a stand-in outlet (no LSL needed)."""

    def make_stream(self, n_channels):
        from OpenMuse.stream import SensorStream

        outlet = SimpleNamespace(n_channels=n_channels)
        return SensorStream(outlet=outlet, clock=None, timestamps="device")

    def test_relative_device_seconds_with_gap(self):
        from OpenMuse.stream import _decode_with_channel_padding

        lines = read_lines("data_new_firmware.txt")
        lines = lines[:400] + lines[450:]
        stream = self.make_stream(8)
        chunks = []
        for line in lines:
            pkts = parse_message(line)["EEG"]
            if pkts:
                array, stream = _decode_with_channel_padding("EEG", pkts, stream, False)
                chunks.append(array)
        out = np.concatenate(chunks)
        self.assertEqual(out.shape[1], 9)
        t = out[:, 0]
        self.assertLess(t[0], 0)  # first samples precede the first stamp
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertGreater(np.diff(t).max(), 1.0)  # the 1.4 s gap is kept
        self.assertIsNone(stream.base_time)  # legacy state untouched

    def test_old_firmware_falls_back_once(self):
        from OpenMuse.stream import _decode_with_channel_padding

        lines = read_lines("data_p1034.txt")[:40]
        stream = self.make_stream(4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for line in lines:
                pkts = parse_message(line)["EEG"]
                if pkts:
                    array, stream = _decode_with_channel_padding(
                        "EEG", pkts, stream, False
                    )
        self.assertTrue(stream.device_fallback)
        self.assertEqual(
            sum("no device clock stamps" in str(w.message) for w in caught), 1
        )
        self.assertGreaterEqual(array[0, 0], 0)  # legacy relative time


class TestStreamCliFlag(unittest.TestCase):
    def test_timestamps_flag_passed_through(self):
        from unittest import mock

        import OpenMuse.stream as stream_mod
        from OpenMuse.cli import main

        with mock.patch.object(stream_mod, "stream") as mock_stream:
            main(["stream", "--address", "AA:BB"])
            self.assertEqual(mock_stream.call_args.kwargs["timestamps"], "legacy")
            main(["stream", "--address", "AA:BB", "--timestamps", "device"])
            self.assertEqual(mock_stream.call_args.kwargs["timestamps"], "device")


if __name__ == "__main__":
    unittest.main()
