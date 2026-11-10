"""
Bluetooth adapter selection (Linux/BlueZ)
=========================================

BlueZ numbers controllers (hci0, hci1, ...) in probe order, so the name of a
USB dongle changes with what else is plugged in. ``--adapter`` takes a
comma-separated list of controller MAC addresses and/or hciN names; the first
entry that matches a present controller wins. A MAC list lets one setting
cover several interchangeable dongles.

The controllers are read from BlueZ over the system D-Bus at every connect
attempt, so an adapter that appears later is picked up by the next attempt
of ``--auto-reconnect``. No match raises BleakError, which the reconnect loop
retries like any other connect failure.
"""

import re
from typing import Dict, List, Optional

from bleak.exc import BleakError

_HCI_RE = re.compile(r"^hci[0-9]+$")
_MAC_RE = re.compile(r"^[0-9A-F]{2}(:[0-9A-F]{2}){5}$")


def parse_adapter_spec(spec: Optional[str]) -> List[str]:
    """Split an --adapter value into normalized entries.

    MACs are upper-cased; hciN names are kept. Raises ValueError for an
    entry that is neither.
    """
    entries = []
    for raw in (spec or "").split(","):
        item = raw.strip()
        if not item:
            continue
        if _HCI_RE.match(item):
            entries.append(item)
        elif _MAC_RE.match(item.upper()):
            entries.append(item.upper())
        else:
            raise ValueError(
                f"adapter entry {item!r} is neither a MAC address nor an hciN name"
            )
    return entries


def pick_adapter(entries: List[str], present: Dict[str, str]) -> Optional[str]:
    """Return the hciN name of the first entry found in `present`.

    `present` maps controller names (hci0) to their MAC addresses.
    """
    by_mac = {mac.upper(): name for name, mac in present.items()}
    for item in entries:
        if item in present:
            return item
        if item in by_mac:
            return by_mac[item]
    return None


async def list_bluez_adapters() -> Dict[str, str]:
    """Map BlueZ controller names to MAC addresses (system D-Bus)."""
    from dbus_fast import BusType, Message, MessageType
    from dbus_fast.aio import MessageBus

    bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
    try:
        reply = await bus.call(
            Message(
                destination="org.bluez",
                path="/",
                interface="org.freedesktop.DBus.ObjectManager",
                member="GetManagedObjects",
            )
        )
    finally:
        bus.disconnect()
    if reply.message_type == MessageType.ERROR:
        raise BleakError(f"BlueZ GetManagedObjects failed: {reply.error_name}")
    adapters = {}
    for path, interfaces in reply.body[0].items():
        props = interfaces.get("org.bluez.Adapter1")
        if props is not None and "Address" in props:
            adapters[path.rsplit("/", 1)[-1]] = props["Address"].value
    return adapters


async def resolve_adapter(spec: Optional[str]) -> Optional[str]:
    """Resolve an --adapter value to a present hciN name.

    Returns None for an empty spec (BlueZ default adapter). Raises
    BleakError when no entry matches a present controller.
    """
    entries = parse_adapter_spec(spec)
    if not entries:
        return None
    present = await list_bluez_adapters()
    name = pick_adapter(entries, present)
    if name is None:
        found = ", ".join(f"{n} {m}" for n, m in sorted(present.items())) or "none"
        raise BleakError(
            f"no Bluetooth adapter matches {', '.join(entries)} (present: {found})"
        )
    return name
