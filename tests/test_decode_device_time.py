"""Device clock fields: pkt_counter, pkt_coarse, subpkt_index/fine, device_time_ns.

New firmware (0x88 status packets) counts pkt_coarse in 2**28 ns and
subpkt_fine in 100 ns; old firmware (0x98) counts pkt_coarse in milliseconds
and leaves device_time_ns as None. See the decode module docstring.
"""

import os
import unittest
from datetime import datetime

import numpy as np

from OpenMuse.decode import (
    DEVICE_COARSE_UNIT_NS,
    DEVICE_FINE_UNIT_NS,
    SENSORS,
    _parse_data_subpackets,
    _parse_packets,
    make_timestamps,
    parse_message,
)

TEST_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")
NEW_FIRMWARE = ("data_new_firmware.txt", "test_device2.txt")
OLD_FIRMWARE = ("data_p1034.txt", "test_optics16.txt")
UUID = "273e0013-4c4d-454d-96be-f03bac821358"


def read_lines(name, limit=None):
    with open(os.path.join(TEST_DATA, name), "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines[:limit] if limit else lines


def iter_packets(lines):
    """Yield (message_time, packet dict) in wire order."""
    for line in lines:
        ts, uuid, hexstring = line.split("\t", 2)
        message_time = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        payload = bytes.fromhex(hexstring.strip())
        for pkt in _parse_packets(payload, message_time, uuid):
            yield message_time, pkt


def all_subpackets(lines):
    for line in lines:
        for subpkts in parse_message(line).values():
            yield from subpkts


def packet(counter, coarse, tag, index, fine, body, extra=b""):
    """Build one packet: 14-byte header, primary body, extra subpackets."""
    header = bytearray(14)
    header[0] = 14 + len(body) + len(extra)
    header[1:3] = counter.to_bytes(2, "little")
    header[3:9] = coarse.to_bytes(6, "little")
    header[9] = tag
    header[10] = index
    header[11:14] = fine.to_bytes(3, "little", signed=True)
    return bytes(header) + body + extra


def subpacket(tag, index, fine, body):
    return bytes((tag, index)) + fine.to_bytes(3, "little", signed=True) + body


def message(payload, ts="2026-01-01T00:00:00+00:00"):
    return f"{ts}\t{UUID}\t{payload.hex()}"


class TestDeviceTimeFields(unittest.TestCase):
    def test_fields_on_every_subpacket_including_first(self):
        for name in NEW_FIRMWARE + OLD_FIRMWARE:
            with self.subTest(fixture=name):
                n_first = 0
                for s in all_subpackets(read_lines(name, 500)):
                    self.assertIsInstance(s["pkt_counter"], int)
                    self.assertIsInstance(s["pkt_coarse"], int)
                    self.assertIsInstance(s["subpkt_index"], int)
                    self.assertIsInstance(s["subpkt_fine"], int)
                    if name in NEW_FIRMWARE:
                        self.assertIsInstance(s["device_time_ns"], int)
                        self.assertEqual(
                            s["device_time_ns"],
                            s["pkt_coarse"] * DEVICE_COARSE_UNIT_NS
                            + s["subpkt_fine"] * DEVICE_FINE_UNIT_NS,
                        )
                    else:
                        self.assertIsNone(s["device_time_ns"])
                    if s["subpkt_unknown"] is None:
                        n_first += 1
                    else:
                        self.assertEqual(
                            s["subpkt_fine"],
                            int.from_bytes(s["subpkt_unknown"], "little", signed=True),
                        )
                self.assertGreater(n_first, 0)

    def test_packet_counter_steps_by_one(self):
        for name in NEW_FIRMWARE + OLD_FIRMWARE:
            with self.subTest(fixture=name):
                counters = [p["pkt_counter"] for _, p in iter_packets(read_lines(name))]
                steps = np.diff(counters) % (1 << 16)
                self.assertTrue((steps == 1).all())

    def test_first_subpacket_index_continues_the_stream(self):
        for name in NEW_FIRMWARE + OLD_FIRMWARE:
            with self.subTest(fixture=name):
                by_tag = {}
                for _, pkt in iter_packets(read_lines(name)):
                    for s in _parse_data_subpackets(pkt):
                        by_tag.setdefault(s["tag_byte"], []).append(s["subpkt_index"])
                for tag, idx in by_tag.items():
                    steps = np.diff(idx) % 256
                    self.assertTrue((steps == 1).all(), f"tag 0x{tag:02x}")

    def test_eeg_stamps_step_by_subpacket_period(self):
        for name in NEW_FIRMWARE:
            with self.subTest(fixture=name):
                stamps, same_packet = [], []
                for _, pkt in iter_packets(read_lines(name, 2000)):
                    subs = [
                        s for s in _parse_data_subpackets(pkt) if s["tag_byte"] == 0x12
                    ]
                    for k, s in enumerate(subs):
                        stamps.append(s["device_time_ns"])
                        same_packet.append(k > 0)
                cfg = SENSORS[0x12]
                period_ns = cfg["n_samples"] * 10**9 // int(cfg["rate"])
                steps = np.diff(np.array(stamps, dtype=np.int64))
                exact = steps == period_ns
                # Inside a packet the step is always exactly one period;
                # across packets the stamp jitters now and then.
                self.assertTrue(exact[np.array(same_packet[1:])].all())
                self.assertGreater(exact.mean(), 0.85)

    def test_coarse_clock_matches_host_time(self):
        # test_device2.txt was recorded with the headband clock set.
        for message_time, pkt in iter_packets(read_lines("test_device2.txt")):
            device_s = pkt["pkt_coarse"] * DEVICE_COARSE_UNIT_NS / 1e9
            self.assertLess(abs(message_time.timestamp() - device_s), 2.0)

    def test_coarse_clock_rate_without_wall_time(self):
        # data_new_firmware.txt: clock not set to wall time, same tick rate.
        host, coarse = [], []
        for message_time, pkt in iter_packets(read_lines("data_new_firmware.txt")):
            host.append(message_time.timestamp())
            coarse.append(pkt["pkt_coarse"])
        slope = np.polyfit(np.array(host) - host[0], np.array(coarse) - coarse[0], 1)[0]
        self.assertAlmostEqual(slope * DEVICE_COARSE_UNIT_NS / 1e9, 1.0, delta=0.01)

    def test_hand_built_negative_fine(self):
        coarse = 6_500_000_000
        eeg_body = bytes(28)
        extra = subpacket(0x12, 8, -1, eeg_body)
        payload = packet(0x1234, coarse, 0x12, 7, -12345, eeg_body, extra)
        first, second = parse_message(message(payload))["EEG"]
        for s in (first, second):
            self.assertEqual(s["pkt_counter"], 0x1234)
            self.assertEqual(s["pkt_coarse"], coarse)
        self.assertEqual(first["subpkt_index"], 7)
        self.assertEqual(first["subpkt_fine"], -12345)
        self.assertIsNone(first["subpkt_unknown"])
        self.assertEqual(first["device_time_ns"], coarse * (1 << 28) - 1_234_500)
        self.assertEqual(second["subpkt_index"], 8)
        self.assertEqual(second["subpkt_fine"], -1)
        self.assertEqual(second["subpkt_unknown"], b"\xff\xff\xff")
        self.assertEqual(second["device_time_ns"], coarse * (1 << 28) - 100)
        # Legacy fields keep their old byte ranges.
        self.assertEqual(first["pkt_index"], 0x34)
        self.assertEqual(first["pkt_time_raw"], int.from_bytes(payload[2:6], "little"))

    def test_millisecond_clock_gives_no_device_time(self):
        coarse = 1_733_184_487_175  # old firmware: milliseconds
        payload = packet(1, coarse, 0x12, 0, 415, bytes(28))
        (s,) = parse_message(message(payload))["EEG"]
        self.assertEqual(s["pkt_coarse"], coarse)
        self.assertEqual(s["subpkt_fine"], 415)
        self.assertIsNone(s["device_time_ns"])

    def test_first_subpacket_still_sorts_first_across_index_wrap(self):
        # First subpacket index 255, the next wraps to 0: make_timestamps
        # must keep wire order, as it did when the first index was None.
        first_body = bytes([1, 0]) + bytes(26)
        second_body = bytes([2, 0]) + bytes(26)
        extra = subpacket(0x12, 0, 0, second_body)
        payload = packet(5, 6_500_000_000, 0x12, 255, 0, first_body, extra)
        subs = parse_message(message(payload))["EEG"]
        self.assertEqual([s["subpkt_index"] for s in subs], [255, 0])
        samples, *_ = make_timestamps(subs)
        expected = np.vstack([s["data"] for s in subs])
        np.testing.assert_array_equal(samples[:, 1:], expected)


if __name__ == "__main__":
    unittest.main()
