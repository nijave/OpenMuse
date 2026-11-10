"""Tests for --adapter: spec parsing, matching, resolution and plumbing.

No D-Bus or BLE is involved: list_bluez_adapters is patched with a fake
controller map.
"""

import asyncio
import contextlib
import importlib
import io
import unittest
from unittest import mock

from bleak.exc import BleakError

from OpenMuse import adapter as adapter_mod
from OpenMuse.adapter import parse_adapter_spec, pick_adapter, resolve_adapter
from OpenMuse.cli import main

stream_mod = importlib.import_module("OpenMuse.stream")

UB500 = "58:D8:12:0C:77:B6"
UB500_PLUS = "18:69:45:76:F6:7C"


def resolve_with(present, spec):
    fake = mock.AsyncMock(return_value=present)
    with mock.patch.object(adapter_mod, "list_bluez_adapters", fake):
        return asyncio.run(resolve_adapter(spec)), fake


class ParseTests(unittest.TestCase):
    def test_empty_means_default(self):
        self.assertEqual(parse_adapter_spec(None), [])
        self.assertEqual(parse_adapter_spec(""), [])
        self.assertEqual(parse_adapter_spec(" , "), [])

    def test_macs_upper_cased_and_hci_kept(self):
        self.assertEqual(
            parse_adapter_spec("18:69:45:76:f6:7c, hci1"),
            [UB500_PLUS, "hci1"],
        )

    def test_rejects_other_values(self):
        for bad in ("usb:v2357p0604", "hci", "18:69:45:76:F6", "default"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_adapter_spec(bad)


class PickTests(unittest.TestCase):
    present = {"hci0": "34:C3:D2:B1:98:75", "hci1": UB500}

    def test_first_present_entry_wins(self):
        self.assertEqual(pick_adapter([UB500_PLUS, UB500], self.present), "hci1")

    def test_hci_name(self):
        self.assertEqual(pick_adapter(["hci0"], self.present), "hci0")

    def test_no_match(self):
        self.assertIsNone(pick_adapter([UB500_PLUS, "hci5"], self.present))

    def test_mac_case_from_bluez_ignored(self):
        self.assertEqual(pick_adapter([UB500], {"hci2": UB500.lower()}), "hci2")


class ResolveTests(unittest.TestCase):
    def test_empty_spec_skips_dbus(self):
        name, fake = resolve_with({}, "")
        self.assertIsNone(name)
        fake.assert_not_called()

    def test_resolves_mac_to_name(self):
        name, _ = resolve_with({"hci0": UB500_PLUS}, f"{UB500_PLUS},{UB500}")
        self.assertEqual(name, "hci0")

    def test_missing_adapter_raises_bleak_error(self):
        with self.assertRaises(BleakError) as ctx:
            resolve_with({"hci0": "34:C3:D2:B1:98:75"}, UB500)
        self.assertIn(UB500, str(ctx.exception))
        self.assertIn("hci0 34:C3:D2:B1:98:75", str(ctx.exception))

    def test_no_controllers_at_all(self):
        with self.assertRaises(BleakError) as ctx:
            resolve_with({}, UB500)
        self.assertIn("present: none", str(ctx.exception))


class CliTests(unittest.TestCase):
    def test_adapter_passed_to_stream(self):
        with mock.patch.object(stream_mod, "stream") as mock_stream:
            main(["stream", "--address", "AA:BB", "--adapter", f"{UB500_PLUS},{UB500}"])
        self.assertEqual(
            mock_stream.call_args.kwargs["adapter"], f"{UB500_PLUS},{UB500}"
        )

    def test_adapter_default_none(self):
        with mock.patch.object(stream_mod, "stream") as mock_stream:
            main(["stream", "--address", "AA:BB"])
        self.assertIsNone(mock_stream.call_args.kwargs["adapter"])

    def test_bad_adapter_rejected(self):
        with mock.patch.object(stream_mod, "stream") as mock_stream, \
                contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            main(["stream", "--address", "AA:BB", "--adapter", "usb:v2357p0604"])
        mock_stream.assert_not_called()


if __name__ == "__main__":
    unittest.main()
