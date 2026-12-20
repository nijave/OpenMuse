"""
Muse BLE Message Parser
============================================

Implementation that follows the actual message structure:
MESSAGE → PACKET → DATA SUBPACKETS

Message Structure:
------------------
Each BLE MESSAGE contains one or more PACKETS. Each PACKET has a 14-byte header
followed by a data section containing multiple DATA SUBPACKETS:

MESSAGE (BLE transmission with timestamp)
  └─ PACKET (14-byte header + data section)
       ├─ Header bytes 0-8: [length (1)][pkt_counter (2)][pkt_coarse (6)]
       ├─ Header bytes 9-13: the first subpacket's own 5-byte header
       │    [TAG (1)][subpkt_index (1)][subpkt_fine (3)]; its data has no
       │    further header and starts the data section
       └─ Additional Subpackets: [TAG (1 byte)][Header (4 bytes)][Data (variable)]
            ├─ TAG: Sensor type identifier (e.g., 0x47=ACCGYRO, 0x12=EEG8)
            ├─ subpkt_index: Per-TAG sequence counter (0-255, wraps), consecutive
            │    across the first and the additional subpackets
            ├─ subpkt_fine: signed 24-bit little-endian time offset from the
            │    packet's coarse clock (the bytes kept as subpkt_unknown)
            └─ Sensor data: Variable length depending on sensor type

Device clock (pkt_counter, pkt_coarse, subpkt_fine, device_time_ns):
--------------------------------------------------------------------
Checked against every fixture in tests/test_data and an overnight recording.

- pkt_counter (bytes 1-2, uint16 LE) counts packets and wraps at 65536. In
  every fixture it steps by exactly +1 between packets; gaps are lost packets.
- pkt_coarse (bytes 3-8, uint48 LE) is a device clock. Its unit depends on the
  firmware generation:
    * New firmware (0x88 status packets; data_new_firmware*.txt,
      test_device2.txt): units of 2**28 ns (0.268435456 s). It advances
      3.7254 ticks per host second, and stays within 0.4 s of host time when
      the headband clock is set (test_device2.txt). In data_new_firmware.txt
      the clock is about 408 days behind the host, but runs at the same rate.
      subpkt_fine is in units of 100 ns, and
      device_time_ns = pkt_coarse * 2**28 + subpkt_fine * 100 is the time of
      the subpacket's last sample (ns, on the device clock). Consecutive EEG
      subpackets in one packet are always exactly one subpacket period apart
      (n_samples / 256 s); across packets about 9 in 10 are.
    * Old firmware (0x98 status packets; the data_p*.txt and other 2025
      fixtures): pkt_coarse counts milliseconds (about 1000 ticks per host
      second), and subpkt_fine does not step by the subpacket period in any
      unit tried. device_time_ns is None for these packets. The two
      generations are told apart by the size of pkt_coarse: a millisecond
      count of any date after 2004 is at least 2**40, while 2**40 ticks of
      2**28 ns is far in the future (DEVICE_COARSE_MS_MIN).

Legacy fields: pkt_index (byte 1 only), pkt_time_raw (bytes 2-5 as one uint32)
and pkt_time (pkt_time_raw / 256 kHz) come from an earlier reading of the
header that straddles the counter and the clock. They are kept unchanged for
compatibility because make_timestamps orders subpackets with them, but they
are not a 256 kHz clock. pkt_unknown1, pkt_unknown2 and subpkt_unknown are
the raw bytes of pkt_coarse and subpkt_fine, also kept unchanged.

Timestamp Calculation (make_timestamps, legacy):
------------------------------------------------
This is the default of decode_rawdata (timestamps="legacy") and of the live
stream. It counts samples from the stream start at the nominal rate, so lost
subpackets and BLE gaps leave no gap, and long runs drift from the device
clock when the true rate differs from nominal. For new firmware,
decode_rawdata(timestamps="device") uses make_device_timestamps instead:
sample times from the device stamps, fitted run by run
(OpenMuse.device_timing), with gaps kept. The description below is of the
legacy method.

Multiple packets often share identical pkt_time values (~99% of packets are in duplicate groups).

Timestamp generation per message:
  1. Sort packets by (pkt_time, pkt_index, subpkt_index)
     - pkt_index: Packet sequence counter (0-255), ensures correct ordering of duplicates
     - Analysis: pkt_index provides 100% correct temporal ORDERING within duplicate groups,
       though indices may have gaps (not strictly consecutive, as some packets arrive with
       different timestamps). The arrival order always matches pkt_index order.
  2. Use first packet's pkt_time as anchor
  3. Generate uniform timestamps: anchor + (sample_index / sampling_rate)

Hardware Timing Artifacts:
  - ~3-4% of pkt_time values have timing inversions (timestamps go backwards)
  - pkt_index provides correct ordering (100% accurate for packet sequencing)
  - Inversions likely due to async sensor buffering and clock jitter
  - Final monotonicity ensured by stream.py buffering/sorting before LSL output

"""

import struct
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union
from datetime import datetime
import numpy as np
import pandas as pd


# Protocol constants
PACKET_HEADER_SIZE = 14  # Size of packet header in bytes
SUBPACKET_HEADER_SIZE = 5  # Size of subpacket header (TAG + 4 bytes)
# Divisor for the legacy pkt_time field (pkt_time_raw / DEVICE_CLOCK_HZ). Not a
# real device clock: pkt_time_raw straddles the packet counter and the clock.
DEVICE_CLOCK_HZ = 256000.0
# Device clock units (new firmware; see the module docstring).
DEVICE_COARSE_UNIT_NS = 1 << 28  # pkt_coarse tick: 2**28 ns = 0.268435456 s
DEVICE_FINE_UNIT_NS = 100  # subpkt_fine tick: 100 ns
# Old firmware counts pkt_coarse in milliseconds; such values are at least this
# large (any date after 2004), and device_time_ns is left as None for them.
DEVICE_COARSE_MS_MIN = 1 << 40

# Sensor configuration mapping
# Maps TAG byte to sensor type, channels, samples, sampling rate, and data length
#
# The firmware builds each TAG as (freq_code << 4) | sensor_type: low nibble
# 1/2 = EEG (4/8 ch), 3 = DRL/REF, 4/5/6 = optics (4/8/16 ch), 7 = IMU,
# 8 = battery/status; high nibble 1 = 256 Hz, 2 = 128, 3 = 64, 4 = 52,
# 5 = 32, 6 = 16, 8 = 1 Hz. A sweep of all 23 Muse S Athena (MS-03) presets
# on firmware 3.1.29 (p1021-p1029, p102a, p1031-p1036, p1041-p1046, p21)
# produced only the tags listed below, each at a single rate, so the table
# is complete for Athena. The vendor preset list documents two Muse S gen-2
# (MS-02) presets, p54 and p55, that stream EEG at 128 Hz with 16 Hz DRL/REF;
# those would arrive as 0x21/0x22 (EEG) and 0x63 (DRL/REF) and are not
# handled here (no capture exists). tests/test_decode.py guards against any
# fixture carrying a tag missing from this table.
SENSORS = {
    0x11: {
        "type": "EEG",
        "n_channels": 4,
        "n_samples": 4,
        "rate": 256.0,
        "data_len": 28,
    },
    0x12: {
        "type": "EEG",
        "n_channels": 8,
        "n_samples": 2,
        "rate": 256.0,
        "data_len": 28,
    },
    0x34: {
        "type": "OPTICS",
        "n_channels": 4,
        "n_samples": 3,
        "rate": 64.0,
        "data_len": 30,
    },
    0x35: {
        "type": "OPTICS",
        "n_channels": 8,
        "n_samples": 2,
        "rate": 64.0,
        "data_len": 40,
    },
    0x36: {
        "type": "OPTICS",
        "n_channels": 16,
        "n_samples": 1,
        "rate": 64.0,
        "data_len": 40,
    },
    0x47: {
        "type": "ACCGYRO",
        "n_channels": 6,
        "n_samples": 3,
        "rate": 52.0,
        "data_len": 36,
    },
    # DRL/REF electrode pair (driven-right-leg + reference). 6 samples x 2
    # channels, int16 LE interleaved [DRL, REF, ...]. Validated on firmware
    # 3.1.29 (live headband) and corroborated by a third-party decoder on 3.1.23.
    0x53: {
        "type": "DRL",
        "n_channels": 2,
        "n_samples": 6,
        "rate": 32.0,
        "data_len": 24,
    },
    # New firmware battery/status data is 20 bytes, like 0x98. Longer BLE
    # packets contain additional tagged sensor subpackets, not a larger status
    # body. Consuming them as status data loses samples and breaks framing.
    #
    # Both tags carry the same body: 10 little-endian uint16 fields (one
    # 16-bit field per channel; see BATTERY_CHANNELS and
    # _decode_battery_data). The layout was fitted on 0x88 packets and
    # cross-verified on the 0x98-tagged data_p1041.txt capture.
    0x88: {
        "type": "BATTERY",
        "n_channels": 10,
        "n_samples": 1,
        "rate": 1.0,
        "data_len": 20,
    },
    0x98: {
        "type": "BATTERY",
        "n_channels": 10,
        "n_samples": 1,
        "rate": 1.0,
        "data_len": 20,
    },
}

# Scaling constants
ACC_SCALE = 0.0000610352
GYRO_SCALE = -0.0074768
OPTICS_SCALE = 1.0 / 32768.0
EEG_SCALE = 1450.0 / 16383.0
# µV per count for the DRL/REF pair (TAG 0x53): an unsigned 14-bit count
# spans 0 to 2.9 V, so count 16383 is 2.9e6 µV. Source: libmuse 8.0.9
# ParsedPacket::convert, DRL_REF branch.
DRLREF_SCALE = 2.9e6 / 16383.0

# Standard channel label definitions shared across modules
EEG_CHANNELS = (
    "EEG_TP9",
    "EEG_AF7",
    "EEG_AF8",
    "EEG_TP10",
    "AUX_1",
    "AUX_2",
    "AUX_3",
    "AUX_4",
)

ACCGYRO_CHANNELS = (
    "ACC_X",
    "ACC_Y",
    "ACC_Z",
    "GYRO_X",
    "GYRO_Y",
    "GYRO_Z",
)

# Optics16 (0x36) order validated on firmware 3.1.19; see issue #24.
OPTICS_CHANNELS = (
    "OPTICS_LI_RED",
    "OPTICS_RI_RED",
    "OPTICS_LO_RED",
    "OPTICS_RO_RED",
    "OPTICS_LI_AMB",
    "OPTICS_RI_AMB",
    "OPTICS_LO_AMB",
    "OPTICS_RO_AMB",
    "OPTICS_LI_NIR",
    "OPTICS_RI_NIR",
    "OPTICS_LO_NIR",
    "OPTICS_RO_NIR",
    "OPTICS_LI_IR",
    "OPTICS_RI_IR",
    "OPTICS_LO_IR",
    "OPTICS_RO_IR",
)

# Battery/status packet (TAG 0x88): 10 little-endian 16-bit fields. Field
# identities fitted on 1,071 real status packets across a 37-minute discharge
# (99.9 % → 90.4 %) on firmware 3.1.29; scales confirmed by disassembling the
# vendor SDK's conversion routine (interaxon::nevis::ParsedPacket::convert,
# BATTERY branch, libmuse 8.0.9). Index in this tuple == 16-bit field index
# in the packet body.
BATTERY_CHANNELS = (
    "BATTERY_PERCENT",  # idx 0: raw / 256.0 (verified on data)
    "REMAINING_CAPACITY_MAH",  # idx 1: raw * 5.0/7.0 mAh/LSB (SDK binary)
    "FULL_CAPACITY_MAH",  # idx 2: raw * 5.0/7.0 mAh/LSB (SDK binary)
    "TIME_TO_EMPTY_S",  # idx 3: raw * 5.625; jumpy — gauge uses instantaneous current
    "TIME_TO_FULL_S",  # idx 4: raw * 5.625; 0xFFFF is the "not charging" sentinel → NaN
    "CYCLES",  # idx 5: raw (SDK passes through unscaled); fuel-gauge convention 1 LSB = 1 % of a cycle (480 ≈ 4.8 cycles)
    "BATTERY_AGE_PERCENT",  # idx 6: raw / 256.0; gauge "age" = full/design capacity, can exceed 100 % (~114 % on test device)
    "VOLTAGE_MV",  # idx 7: raw * 0.078125 (78.125 µV/LSB)
    "CURRENT_MA",  # idx 8: int16 raw * 0.15625 (156.25 µA/LSB); negative = discharging
    "TEMPERATURE_C",  # idx 9: int16 raw / 256.0 (headband temperature)
)

# DRL/REF electrode pair: channel 0 = DRL (driven electrode, pinned near the
# 14-bit ADC mid-rail), channel 1 = REF (reference, varies with contact).
DRL_CHANNELS = ("DRL", "REF")


def select_eeg_channels(count: int) -> List[str]:
    if count <= len(EEG_CHANNELS):
        return list(EEG_CHANNELS[:count])
    return [f"EEG_{i+1:02d}" for i in range(count)]


_OPTICS_INDEXES = {
    # Preserve the existing Optics4/8 order; issue #24 only validates Optics16.
    4: (8, 9, 12, 13),
    8: (10, 11, 14, 15, 8, 9, 12, 13),
    16: tuple(range(16)),
}


def select_optics_channels(count: int) -> List[str]:
    indices = _OPTICS_INDEXES.get(count)
    if indices is not None:
        return [OPTICS_CHANNELS[i] for i in indices]
    return [f"OPTICS_{i+1:02d}" for i in range(count)]


def parse_message(message: str) -> Dict[str, List[Dict]]:
    """
    Parse a BLE message into structured data.

    This parser follows the actual message structure:
    MESSAGE → PACKET (14-byte header) → DATA SUBPACKETS (TAG + 4-byte header + data)

    Parameters:
    -----------
    message : str
        Tab-separated string: timestamp, UUID, hex-encoded payload

    Returns:
    --------
    dict : Dictionary with sensor types as keys, lists of subpacket dicts as values
        Keys: "EEG", "ACCGYRO", "OPTICS", "BATTERY", "Unknown"
        Each list contains subpacket dictionaries with decoded sensor data
    """

    # Parse message line
    try:
        ts, uuid, hexstring = message.strip().split("\t", 2)
        message_time = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        payload = bytes.fromhex(hexstring.strip())
    except (ValueError, AttributeError):
        # Malformed message
        return _empty_result()

    # Initialize result dictionary for parsed subpackets
    parsed_data = _empty_result()

    # Step 1: Parse all packets in the message
    packets = _parse_packets(payload, message_time, uuid)

    # Step 2: Parse data subpackets within each packet
    for pkt in packets:
        subpackets = _parse_data_subpackets(pkt)

        # Step 3: Decode data for each subpacket
        for subpkt in subpackets:
            sensor_type = subpkt["sensor_type"]
            decoded = _decode_subpacket_data(subpkt)

            if decoded is not None:
                # Add packet-level metadata to decoded subpacket
                decoded.update(
                    {
                        "pkt_index": pkt["pkt_index"],
                        "pkt_counter": pkt["pkt_counter"],
                        "pkt_coarse": pkt["pkt_coarse"],
                        "pkt_time": pkt["pkt_time"],
                        "pkt_time_raw": pkt["pkt_time_raw"],
                        "message_time": pkt["message_time"],
                        "message_uuid": pkt["message_uuid"],
                    }
                )

                parsed_data[sensor_type].append(decoded)

    # Return raw subpackets for global timestamping
    return parsed_data


def _empty_result() -> Dict[str, List]:
    """Create empty result dictionary with all sensor types."""
    return {
        "EEG": [],
        "ACCGYRO": [],
        "OPTICS": [],
        "BATTERY": [],
        "DRL": [],
        "Unknown": [],
    }


def _empty_result_arrays() -> Dict[str, np.ndarray]:
    """Create empty result dictionary with numpy arrays for all sensor types."""
    return {
        "EEG": np.empty((0, 0)),
        "ACCGYRO": np.empty((0, 0)),
        "OPTICS": np.empty((0, 0)),
        "BATTERY": np.empty((0, 0)),
        "DRL": np.empty((0, 0)),
        "Unknown": np.empty((0, 0)),
    }


def _parse_packets(payload: bytes, message_time: datetime, uuid: str) -> List[Dict]:
    """
    Parse all packets from payload based on declared length.

    Returns list of packet dicts with header information and data section.
    """
    packets = []
    offset = 0

    while offset < len(payload):
        # Need at least PACKET_HEADER_SIZE bytes for packet header
        if offset + PACKET_HEADER_SIZE > len(payload):
            break

        # Read declared packet length
        pkt_len = payload[offset]

        # Reject short declared lengths before accessing header fields.
        if pkt_len < PACKET_HEADER_SIZE or offset + pkt_len > len(payload):
            break

        # Extract full packet
        pkt_bytes = payload[offset : offset + pkt_len]

        # Parse packet header (PACKET_HEADER_SIZE bytes)
        pkt_counter = pkt_bytes[1] | (pkt_bytes[2] << 8)  # uint16 LE
        pkt_coarse = int.from_bytes(pkt_bytes[3:9], "little")  # uint48 LE
        # Legacy fields, kept unchanged for compatibility (see module docstring):
        # pkt_time_raw straddles the counter's high byte and the clock.
        pkt_index = pkt_bytes[1]
        pkt_time_raw = struct.unpack_from("<I", pkt_bytes, 2)[0]
        pkt_time = pkt_time_raw / DEVICE_CLOCK_HZ
        pkt_unknown1 = pkt_bytes[6:9]
        # Bytes 9-13 are the first subpacket's header: TAG, index, fine time.
        pkt_id = pkt_bytes[9]
        first_subpkt_index = pkt_bytes[10]
        first_subpkt_fine = _signed24(pkt_bytes[11:14])
        pkt_unknown2 = pkt_bytes[10:13]

        # Decode pkt_id to get sensor type
        pkt_config = SENSORS.get(pkt_id)
        pkt_type = pkt_config["type"] if pkt_config else None

        # Validate packet
        # Byte 13 is the high byte of the first subpacket's signed fine time,
        # so it is not always 0: old firmware keeps that offset small (byte
        # 13 was 0 in every old-firmware fixture), new firmware does not.
        pkt_valid = (
            pkt_type is not None
            and pkt_len == len(pkt_bytes)
            and pkt_len >= PACKET_HEADER_SIZE
        )

        # Extract data section (everything after header)
        pkt_data = (
            pkt_bytes[PACKET_HEADER_SIZE:]
            if len(pkt_bytes) > PACKET_HEADER_SIZE
            else b""
        )

        packets.append(
            {
                "pkt_len": pkt_len,
                "pkt_index": pkt_index,
                "pkt_counter": pkt_counter,
                "pkt_coarse": pkt_coarse,
                "first_subpkt_index": first_subpkt_index,
                "first_subpkt_fine": first_subpkt_fine,
                "pkt_time": pkt_time,
                "pkt_time_raw": pkt_time_raw,
                "pkt_unknown1": pkt_unknown1,
                "pkt_id": pkt_id,
                "pkt_type": pkt_type,
                "pkt_unknown2": pkt_unknown2,
                "pkt_valid": pkt_valid,
                "pkt_data": pkt_data,
                "message_time": message_time,
                "message_uuid": uuid,
            }
        )

        offset += pkt_len

    return packets


def _signed24(b: bytes) -> int:
    """Decode 3 bytes as a signed 24-bit little-endian integer."""
    return int.from_bytes(b, "little", signed=True)


def _device_time_ns(pkt_coarse: int, subpkt_fine: int) -> Optional[int]:
    """
    Device clock stamp of a subpacket's last sample, in ns (Python int).

    pkt_coarse * 2**28 ns + subpkt_fine * 100 ns. Returns None for old
    firmware, whose pkt_coarse counts milliseconds (see module docstring).
    """
    if pkt_coarse >= DEVICE_COARSE_MS_MIN:
        return None
    return pkt_coarse * DEVICE_COARSE_UNIT_NS + subpkt_fine * DEVICE_FINE_UNIT_NS


def _parse_data_subpackets(pkt: Dict) -> List[Dict]:
    """
    Parse all data subpackets within a packet's data section.

    The packet data section contains:
    1. Primary data (sensor type matching pkt_type, NO TAG, NO 4-byte header, just
       raw data; its TAG, index and fine time are packet header bytes 9-13)
    2. Additional subpackets (each with [TAG][4-byte header][data])

    Returns list of subpacket dicts with raw bytes and metadata.
    """
    subpackets = []
    pkt_data = pkt["pkt_data"]

    # Without a complete, recognized primary body there is no known boundary
    # for additional tags. Never reinterpret primary data as subpacket headers.
    if not pkt["pkt_valid"] or pkt["pkt_type"] is None:
        return subpackets
    first_data_len = SENSORS[pkt["pkt_id"]]["data_len"]
    if len(pkt_data) < first_data_len:
        return subpackets

    # The primary subpacket has no header in the data section; its header is
    # packet header bytes 9-13. subpkt_unknown stays None for it, as before.
    pkt_coarse = pkt["pkt_coarse"]
    first_fine = pkt["first_subpkt_fine"]
    subpackets.append(
        {
            "sensor_type": pkt["pkt_type"],
            "tag_byte": pkt["pkt_id"],
            "subpkt_index": pkt["first_subpkt_index"],
            "subpkt_unknown": None,
            "subpkt_fine": first_fine,
            "device_time_ns": _device_time_ns(pkt_coarse, first_fine),
            "data_bytes": pkt_data[:first_data_len],
        }
    )
    offset = first_data_len

    # Step 2: Parse all additional subpackets (each with TAG + 4-byte header + data)
    while offset < len(pkt_data):
        # Check if we have enough bytes for TAG + header
        if offset + SUBPACKET_HEADER_SIZE > len(pkt_data):
            break

        tag_byte = pkt_data[offset]

        # Validate TAG (must be a known sensor TAG)
        if tag_byte not in SENSORS:
            break

        sensor_type = SENSORS[tag_byte]["type"]

        # Parse 4-byte subpacket header
        subpkt_index = pkt_data[offset + 1]
        # Raw bytes of the signed 24-bit fine time (legacy name kept).
        subpkt_unknown = pkt_data[offset + 2 : offset + SUBPACKET_HEADER_SIZE]
        subpkt_fine = _signed24(subpkt_unknown)

        # Get data length from SENSORS config
        data_len = SENSORS[tag_byte].get("data_len", 0)

        if data_len == 0:
            # Unknown data length, skip this TAG
            break

        # Check if we have enough bytes for full subpacket
        if offset + SUBPACKET_HEADER_SIZE + data_len > len(pkt_data):
            break

        # Extract data bytes
        data_bytes = pkt_data[
            offset + SUBPACKET_HEADER_SIZE : offset + SUBPACKET_HEADER_SIZE + data_len
        ]

        subpackets.append(
            {
                "sensor_type": sensor_type,
                "tag_byte": tag_byte,
                "subpkt_index": subpkt_index,
                "subpkt_unknown": subpkt_unknown,
                "subpkt_fine": subpkt_fine,
                "device_time_ns": _device_time_ns(pkt_coarse, subpkt_fine),
                "data_bytes": data_bytes,
            }
        )

        # Move to next subpacket
        offset += SUBPACKET_HEADER_SIZE + data_len

    return subpackets


def _decode_subpacket_data(subpkt: Dict) -> Optional[Dict]:
    """
    Decode data bytes based on TAG byte configuration.

    Returns dict with:
        - data: np.ndarray with decoded values (no timestamps)
        - subpkt_index: per-TAG index value (set for the first subpacket too)
        - subpkt_unknown: raw fine-time bytes (None for first subpacket)
        - subpkt_fine: signed fine time offset from pkt_coarse
        - device_time_ns: device stamp of the last sample in ns, or None
          (old firmware)
        - sensor_type: type string
        - n_channels: number of channels
        - n_samples: number of samples

    Returns None if sensor type is not decodable (e.g., "Unknown").
    """
    sensor_type = subpkt["sensor_type"]
    data_bytes = subpkt["data_bytes"]
    tag_byte = subpkt["tag_byte"]

    # Skip Unknown type (no decoder yet)
    if sensor_type == "Unknown":
        return None

    # Get configuration from TAG (cache lookup to avoid redundant dictionary access)
    config = SENSORS.get(tag_byte)
    if config is None:
        return None

    n_channels = config["n_channels"]
    n_samples = config["n_samples"]

    # Decode based on sensor type
    if sensor_type == "ACCGYRO":
        data = _decode_accgyro_data(data_bytes)
    elif sensor_type == "BATTERY":
        data = _decode_battery_data(data_bytes, tag_byte)
    elif sensor_type == "DRL":
        data = _decode_drlref_data(data_bytes)
    elif sensor_type == "EEG":
        data = _decode_eeg_data(data_bytes, n_channels)
    elif sensor_type == "OPTICS":
        data = _decode_optics_data(data_bytes, n_channels)
    else:
        return None

    if data is None:
        return None

    return {
        "sensor_type": sensor_type,
        "tag_byte": tag_byte,  # Include tag_byte for timestamp calculation
        "subpkt_index": subpkt["subpkt_index"],
        "subpkt_unknown": subpkt["subpkt_unknown"],
        "subpkt_fine": subpkt["subpkt_fine"],
        "device_time_ns": subpkt["device_time_ns"],
        "data": data,
        "n_channels": n_channels,
        "n_samples": n_samples,
    }


def _decode_accgyro_data(data_bytes: bytes) -> Optional[np.ndarray]:
    """
    Decode ACCGYRO data (36 bytes → 3 samples × 6 channels).

    Returns: np.ndarray shape (3, 6) with columns [ACC_X, ACC_Y, ACC_Z, GYRO_X, GYRO_Y, GYRO_Z]
    """
    if len(data_bytes) < 36:
        return None

    # Parse 18 int16 values, reshape to 3 samples × 6 channels
    data = np.frombuffer(data_bytes[:36], dtype="<i2", count=18).reshape(3, 6)
    data = data.astype(np.float32)

    # Apply scaling
    data[:, 0:3] *= ACC_SCALE  # Accelerometer
    data[:, 3:6] *= GYRO_SCALE  # Gyroscope

    return data


def _decode_drlref_data(data_bytes: bytes) -> Optional[np.ndarray]:
    """
    Decode DRL/REF data (24 bytes → 6 samples × 2 channels, TAG 0x53).

    Channel 0 = DRL (driven electrode), channel 1 = REF (reference). Each
    16-bit little-endian word carries an unsigned 14-bit count (the top two
    bits are ignored, matching libmuse 8.0.9's Ble4DrlBuffer::receive_data).
    Counts are converted to µV with DRLREF_SCALE (2.9e6 / 16383), per
    libmuse 8.0.9's ParsedPacket::convert, DRL_REF branch. Count 0 maps to
    0 µV and 16383 to 2.9e6 µV; the front end rests near count 8224, i.e.
    about 1.45e6 µV (the mid-supply bias). This is the vendor's scale, not
    a provisional one.

    Returns: np.ndarray shape (6, 2) float32 with columns [DRL, REF], in µV
    """
    if len(data_bytes) < 24:
        return None

    # Parse 12 unsigned 16-bit LE words, mask to the low 14 bits, reshape to
    # 6 samples × 2 channels (interleaved [DRL, REF, DRL, REF, ...]).
    data = np.frombuffer(data_bytes[:24], dtype="<u2", count=12).reshape(6, 2)
    data = (data & 0x3FFF).astype(np.float64) * DRLREF_SCALE

    # Values reach 2.9e6 µV with a 177 µV step, so float32 is exact enough.
    return data.astype(np.float32)


def _decode_battery_data(data_bytes: bytes, tag_byte: int) -> Optional[np.ndarray]:
    """
    Decode Battery/status data (TAG 0x88 new firmware, 0x98 legacy).

    Both tags carry the same 20-byte body: 10 little-endian 16-bit fields
    (Samples_10x16bit in the vendor firmware), decoded per BATTERY_CHANNELS.

    The field identities were fitted on 1,071 real 0x88 status packets
    (37-minute discharge, 99.9 % → 90.4 %, firmware 3.1.29); the conversion
    scales were confirmed by disassembling the vendor SDK's conversion
    routine (interaxon::nevis::ParsedPacket::convert, BATTERY branch,
    libmuse 8.0.9). The same layout was then verified on the 0x98-tagged
    capture tests/test_data/data_p1041.txt (same firmware era, 59 packets):
    percent tracks idx 0, voltage sits at 3844-3886 mV, current is strictly
    negative while discharging, and FULL_CAPACITY_MAH (idx 2) and
    BATTERY_AGE_PERCENT (idx 6) constants match the 0x88 fit. Field
    confidence:

    - idx 0 BATTERY_PERCENT: verified on data (raw / 256.0).
    - idx 1 REMAINING_CAPACITY_MAH / idx 2 FULL_CAPACITY_MAH: scale
      5.0/7.0 mAh/LSB from the SDK binary (constant 0x3fe6db6db6db6db7),
      consistent with data.
    - idx 3 TIME_TO_EMPTY_S: scale 5.625 from the SDK binary; jumpy because
      the gauge uses instantaneous current.
    - idx 4 TIME_TO_FULL_S: scale 5.625 from the SDK binary; 0xFFFF is the
      "not charging" sentinel and decodes to NaN.
    - idx 5 CYCLES: passed through raw, as the SDK does; fuel-gauge
      convention is 1 LSB = 1 % of a cycle (480 ≈ 4.8 cycles).
    - idx 6 BATTERY_AGE_PERCENT: scale raw / 256.0 from the SDK binary;
      gauge "age" = full/design capacity and can exceed 100 % (~114 % on
      the test device).
    - idx 7 VOLTAGE_MV: verified on data (raw * 0.078125, 78.125 µV/LSB;
      4137 mV at full charge).
    - idx 8 CURRENT_MA: verified on data (int16 raw * 0.15625,
      156.25 µA/LSB); negative = discharging (−9 mA idle … −69 mA at 16-ch
      high-power optics).
    - idx 9 TEMPERATURE_C: scale from the SDK binary (int16 raw / 256.0);
      runs 25.8 → 33.2 °C as the headband warms on the capture.

    Returns: np.ndarray shape (1, 10), or None if fewer than 20 bytes.
    """
    if len(data_bytes) < 20:
        return None

    raw = np.frombuffer(data_bytes[:20], dtype="<u2", count=10)
    data = np.empty(10, dtype=np.float32)
    # A percentage outside 0-100 means the body is not a status record (a
    # mis-framed subpacket, or junk after a short read). Report NaN rather
    # than a plausible-looking wrong number; the other fields are left as
    # decoded so a caller can still inspect them.
    percent = raw[0] / 256.0
    data[0] = percent if 0.0 <= percent <= 100.0 else np.nan
    data[1] = raw[1] * (5.0 / 7.0)
    data[2] = raw[2] * (5.0 / 7.0)
    data[3] = raw[3] * 5.625
    # 0xFFFF = "not charging" sentinel → NaN
    data[4] = raw[4] * 5.625 if raw[4] != 0xFFFF else np.nan
    data[5] = raw[5]  # passed through raw, as the SDK does
    data[6] = raw[6] / 256.0
    data[7] = raw[7] * 0.078125
    data[8] = np.frombuffer(data_bytes[16:18], dtype="<i2", count=1)[0] * 0.15625
    data[9] = np.frombuffer(data_bytes[18:20], dtype="<i2", count=1)[0] / 256.0

    return data.reshape(1, 10)


def _bytes_to_bits(data_bytes: bytes, n_bytes: int) -> List[int]:
    """
    Convert bytes to bit array (LSB first).

    Parameters:
    -----------
    data_bytes : bytes
        Input bytes to convert
    n_bytes : int
        Number of bytes to process

    Returns:
    --------
    list[int] : List of bits (0 or 1), LSB first
    """
    bits = []
    for byte in data_bytes[:n_bytes]:
        for bit_pos in range(8):
            bits.append((byte >> bit_pos) & 1)
    return bits


def _extract_packed_int(bits: List[int], bit_start: int, bit_width: int) -> int:
    """
    Extract an integer from a bit array.

    Parameters:
    -----------
    bits : list[int]
        Bit array (0 or 1 values)
    bit_start : int
        Starting bit position
    bit_width : int
        Number of bits to extract

    Returns:
    --------
    int : Extracted integer value
    """
    int_value = 0
    for bit_idx in range(bit_width):
        if bits[bit_start + bit_idx]:
            int_value |= 1 << bit_idx
    return int_value


def _decode_eeg_data(data_bytes: bytes, n_channels: int) -> Optional[np.ndarray]:
    """
    Decode EEG data (14-bit packed values).

    EEG4: 4 samples × 4 channels = 28 bytes
    EEG8: 2 samples × 8 channels = 28 bytes

    Returns: np.ndarray shape (n_samples, n_channels)
    """
    if len(data_bytes) < 28:
        return None

    # Determine samples per packet
    n_samples = 4 if n_channels == 4 else 2

    # Convert bytes to bit array (LSB first)
    bits = _bytes_to_bits(data_bytes, 28)

    # Parse 14-bit values
    data = np.zeros((n_samples, n_channels), dtype=np.float32)

    for sample_idx in range(n_samples):
        for channel_idx in range(n_channels):
            bit_start = (sample_idx * n_channels + channel_idx) * 14

            # Extract 14 bits and scale to microvolts
            int_value = _extract_packed_int(bits, bit_start, 14)
            data[sample_idx, channel_idx] = int_value * EEG_SCALE

    return data


def _decode_optics_data(data_bytes: bytes, n_channels: int) -> Optional[np.ndarray]:
    """
    Decode Optics data (20-bit packed values).

    Sensor Positioning:
    -------------------
    Sensors are positioned as: Left Outer (LO) → Left Inner (LI) → Right Inner (RI) → Right Outer (RO)

    Signal Types:
    -------------
    - NIR: 730nm wavelength (near-infrared)
    - IR: 850nm wavelength (infrared)
    - RED: Red wavelength
    - AMB: Ambient light

    Channel Configurations:
    -----------------------
    Optics4:  3 samples × 4 channels = 30 bytes
              Channels: LI_NIR, RI_NIR, LI_IR, RI_IR (inner sensors only)

    Optics8:  2 samples × 8 channels = 40 bytes
              Channels: LO_NIR, RO_NIR, LO_IR, RO_IR, LI_NIR, RI_NIR, LI_IR, RI_IR

    Optics16: 1 sample × 16 channels = 40 bytes
              Channels: RED, AMB, NIR, IR; each in LI, RI, LO, RO order

    Returns: np.ndarray shape (n_samples, n_channels)
    """
    # Determine samples per packet and required bytes
    if n_channels == 4:
        n_samples = 3
        bytes_needed = 30
    elif n_channels == 8:
        n_samples = 2
        bytes_needed = 40
    elif n_channels == 16:
        n_samples = 1
        bytes_needed = 40
    else:
        return None

    if len(data_bytes) < bytes_needed:
        return None

    # Convert bytes to bit array (LSB first)
    bits = _bytes_to_bits(data_bytes, bytes_needed)

    # Parse 20-bit values
    data = np.zeros((n_samples, n_channels), dtype=np.float32)

    for sample_idx in range(n_samples):
        for channel_idx in range(n_channels):
            bit_start = (sample_idx * n_channels + channel_idx) * 20

            # Extract 20 bits and scale
            int_value = _extract_packed_int(bits, bit_start, 20)
            data[sample_idx, channel_idx] = int_value * OPTICS_SCALE

    return data


# ============================================================================
# Timestamp Resampling Functions
# ============================================================================
# Convenience Functions
# ============================================================================


def _legacy_sort_index(s: Dict) -> int:
    """
    Within-packet sort key of make_timestamps: -1 for a packet's first subpacket.

    The first subpacket used to have subpkt_index None and so sorted first.
    It now carries its real index, which can be 255 while later subpackets of
    the same packet have wrapped to 0, so sorting on it would reorder them and
    change timestamps. The first subpacket is still the one whose
    subpkt_unknown is None.
    """
    if s["subpkt_index"] is None or (
        "subpkt_unknown" in s and s["subpkt_unknown"] is None
    ):
        return -1
    return s["subpkt_index"]


def _vote_stream_width(subpackets: List[Dict], default_n_samples: int) -> int:
    """
    Channel count of a stream that may mix subpacket widths.

    The stream width is the width carrying the most samples across all
    subpackets (ties go to the wider width), NOT the first subpacket's
    width: a preset switch mid-recording can mix EEG4 (0x11) and EEG8
    (0x12) subpackets into one EEG stream (likewise Optics4/8/16), and
    taking the first subpacket's width would crash the row assignment.
    Subpackets with data.ndim != 2 are malformed and cannot vote.
    """
    width_votes = {}
    for subpkt in subpackets:
        data = subpkt["data"]
        if data.ndim != 2:
            continue
        votes = width_votes.get(data.shape[1], 0)
        width_votes[data.shape[1]] = votes + subpkt.get("n_samples", default_n_samples)
    if width_votes:
        return max(width_votes, key=lambda w: (width_votes[w], w))
    return 1


def _fit_stream_width(
    data: np.ndarray, n_samples: int, stream_width: int, stream_sensor_type
) -> tuple:
    """
    Bring one subpacket's data to the stream width: (data or None, padded).

    Mixed-width tolerance: never raise on a shape mismatch. A malformed
    (non-2D) or width-mismatched subpacket that cannot be padded gives None
    (the caller drops and counts it). A narrower EEG subpacket is NaN-padded:
    real values in the leading channels, NaN for the absent higher-numbered
    channels. EEG4's channels 0-3 (TP9/AF7/AF8/TP10) are a true prefix of
    EEG8's; Optics4 is a different sensor selection, not the first four
    channels of Optics16, so optics are never padded.
    """
    if data.ndim != 2:
        return None, False
    width = data.shape[1]
    if width == stream_width:
        return data, False
    if stream_sensor_type == "EEG" and width < stream_width:
        padded = np.full((n_samples, stream_width), np.nan, dtype=np.float32)
        padded[:, :width] = data
        return padded, True
    return None, False


def make_timestamps(
    subpackets: List[Dict],
    base_time: Optional[float] = None,
    wrap_offset: int = 0,
    last_abs_tick: int = 0,
    sample_counter: int = 0,
) -> tuple[np.ndarray, float, int, int, int]:
    """
    Add timestamps to a list of subpackets for a single sensor type and return as numpy array.

    This implements global timestamping: all subpackets are sorted by device time before
    applying wraparound detection and timestamp generation. This prevents artificial gaps
    that occur when per-message timestamping triggers false wraparound detection due to
    timing inversions between messages.

    Global Timestamping Logic:
    --------------------------
    1. **Global Sorting**: Sort ALL subpackets by (pkt_time_raw, pkt_index, subpkt_index)
       - Ensures correct temporal order across message boundaries
       - Handles BLE packet reordering and timing jitter

    2. **Unified Wraparound Detection**: Apply 32-bit clock wraparound logic once across
       all subpackets, preventing false detections from cross-message inversions

    3. **Stream-Relative Timestamp Generation**: Generate timestamps relative to stream start
       (base_time = 0.0), ensuring uniform spacing at declared sampling rates while
       maintaining device timing precision through tick-based calculations

    4. **State Management**: For streaming, maintain state across calls to handle ongoing
       data streams with correct wraparound detection

    Parameters:
    -----------
    subpackets : List[Dict]
        List of subpacket dicts for a single sensor type
    base_time : float, optional
        Base time for timestamp calculation. If None, defaults to 0.0 for streaming
        applications (relative to stream start) instead of device boot time.
    wrap_offset : int
        Current wraparound offset for 32-bit clock
    last_abs_tick : int
        Last absolute tick value for wraparound detection
    sample_counter : int
        Current sample counter for monotonic timestamping

    Returns:
    --------
    tuple : (array, base_time, wrap_offset, last_abs_tick, sample_counter)
        array : np.ndarray with shape (total_samples, n_channels + 1)
            First column is timestamp, remaining columns are sensor data
        base_time, wrap_offset, last_abs_tick, sample_counter : Updated state values
    """
    if len(subpackets) == 0:
        if base_time is None:
            base_time = 0.0
        return np.empty((0, 0)), base_time, wrap_offset, last_abs_tick, sample_counter

    # Get sensor configuration from first subpacket
    first_tag = subpackets[0].get("tag_byte")
    config = SENSORS.get(first_tag, {}) if first_tag else {}
    sampling_rate = config.get("rate", 1.0)
    n_samples_per_subpkt = config.get("n_samples", 1)

    # Sort all subpackets globally by device timestamp and sequence indices
    sorted_subpackets = sorted(
        subpackets,
        key=lambda s: (
            s.get("pkt_time_raw", 0),
            s["pkt_index"],
            _legacy_sort_index(s),
        ),
    )

    # Efficiently collect all data arrays and assign sequential timestamps
    if len(sorted_subpackets) == 0:
        if base_time is None:
            base_time = 0.0
        return np.empty((0, 0)), base_time, wrap_offset, last_abs_tick, sample_counter
    else:
        # Pre-calculate total samples to pre-allocate arrays
        total_samples = sum(
            subpkt.get("n_samples", n_samples_per_subpkt)
            for subpkt in sorted_subpackets
        )

        # Normalise every subpacket to 2D up front (Battery data is 1D) so the
        # width checks below can rely on data.shape[1].
        for subpkt in sorted_subpackets:
            if subpkt["data"].ndim == 1:
                subpkt["data"] = subpkt["data"].reshape(-1, 1)

        stream_width = _vote_stream_width(sorted_subpackets, n_samples_per_subpkt)

        # The EEG-only NaN-padding rule is decided by the stream's sensor type,
        # taken from the first subpacket's TAG. EEG4's channels 0-3 (TP9/AF7/
        # AF8/TP10) are a true prefix of EEG8's, so a narrow EEG subpacket can
        # be padded with NaN for the absent AUX channels; Optics4 is a different
        # physical sensor selection, not the first four channels of Optics16.
        stream_sensor_type = config.get("type")

        # Pre-allocate arrays for efficiency
        data_array = np.empty((total_samples, stream_width), dtype=np.float32)
        times_array = np.empty(total_samples, dtype=np.float64)

        clock_mod = 1 << 32
        first_raw_tick = sorted_subpackets[0]["pkt_time_raw"]

        # Initialize rolling state for this sensor stream if not provided
        if base_time is None:
            # For streaming applications, use 0 as base_time to make timestamps relative
            # to when streaming started, not when device booted. This eliminates the
            # need for re-anchoring in LSL streaming while preserving device timing precision.
            base_time = 0.0
            wrap_offset = 0
            last_abs_tick = first_raw_tick
            sample_counter = 0

        # Track base tick for precision (avoid accumulating floating point error)
        base_tick = first_raw_tick

        row_idx = 0
        n_malformed = 0  # subpackets dropped outright
        n_padded = 0  # narrower subpackets NaN-padded up to the stream width
        n_padded_samples = 0  # samples recovered by NaN-padding

        for subpkt in sorted_subpackets:
            data = subpkt["data"]
            n_samples = subpkt.get("n_samples", n_samples_per_subpkt)
            raw_tick = subpkt.get("pkt_time_raw", first_raw_tick)

            # Expand 32-bit tick into monotonically increasing absolute tick
            tick_diff = raw_tick - last_abs_tick
            abs_tick = raw_tick + wrap_offset

            # previous raw tick in [0, clock_mod)
            prev_raw_tick = last_abs_tick % clock_mod

            # If raw_tick < prev_raw_tick there are two possibilities:
            #  - a true wraparound (prev_raw_tick - raw_tick is large, near clock_mod)
            #  - a small inversion / reordering (prev_raw_tick - raw_tick is small)
            if raw_tick < prev_raw_tick:
                # check how large the backward jump is
                if (prev_raw_tick - raw_tick) > (clock_mod // 2):
                    # treat as true wraparound - increment offset once
                    wrap_offset += clock_mod
                    abs_tick = raw_tick + wrap_offset
                else:
                    # small inversion / jitter - force monotonicity
                    abs_tick = last_abs_tick
            else:
                # normal forward progress
                abs_tick = raw_tick + wrap_offset
                # defensive check: if abs_tick somehow still < last_abs_tick, force monotonicity
                if abs_tick < last_abs_tick:
                    abs_tick = last_abs_tick

            last_abs_tick = abs_tick

            # Use high-precision arithmetic to avoid floating point accumulation errors
            # Calculate time difference from stream start using ticks for precision
            tick_diff = abs_tick - base_tick
            time_diff = tick_diff / DEVICE_CLOCK_HZ

            # Convert to sample index with high precision
            # Use floating point division but minimize operations
            relative_samples_float = time_diff * sampling_rate
            relative_samples = int(round(relative_samples_float))

            # Maintain monotonic sample indices (original behavior)
            # This handles hardware timestamp limitations where multiple subpackets
            # may share identical timestamps
            if relative_samples < sample_counter:
                relative_samples = sample_counter

            # Generate uniform timestamps anchored to stream start (original behavior)
            # Hardware timestamps are used for ordering only, not for actual sample timing
            times = (
                base_time + (relative_samples + np.arange(n_samples)) / sampling_rate
            )

            # Mixed-width tolerance: never raise on a shape mismatch. A
            # malformed (non-2D) or width-mismatched subpacket that cannot be
            # padded is dropped and counted instead of losing the whole stream.
            data, padded = _fit_stream_width(
                data, n_samples, stream_width, stream_sensor_type
            )
            if data is None:
                n_malformed += 1
                continue
            if padded:
                n_padded += 1
                n_padded_samples += n_samples

            # Copy data and timestamps into pre-allocated arrays
            data_array[row_idx : row_idx + n_samples] = data
            times_array[row_idx : row_idx + n_samples] = times

            # Update sample counter
            sample_counter = relative_samples + n_samples
            row_idx += n_samples

    # Add timestamps as first column
    assert base_time is not None  # Should always be set by now
    # Dropped subpackets never advanced row_idx, so trim the pre-allocated
    # arrays down to the rows actually filled.
    if row_idx > 0:
        if n_malformed or n_padded:
            warnings.warn(
                f"decode: {n_malformed} malformed subpacket(s) dropped and "
                f"{n_padded} narrower subpacket(s) NaN-padded while assembling "
                f"a {stream_width}-channel stream ({n_padded_samples} samples "
                "recovered).",
                RuntimeWarning,
                stacklevel=2,
            )
        times_col = times_array[:row_idx].reshape(-1, 1).astype(np.float64)
        return (
            np.hstack((times_col, data_array[:row_idx])),
            base_time,
            wrap_offset,
            last_abs_tick,
            sample_counter,
        )
    else:
        return np.empty((0, 0)), base_time, wrap_offset, last_abs_tick, sample_counter


def make_device_timestamps(subpackets: List[Dict]) -> Optional[tuple]:
    """
    Sample times on the device clock for one sensor stream (new firmware).

    The offline counterpart of make_timestamps that keeps gaps: every sample
    gets a time from the subpackets' device stamps (device_time_ns, the time
    of each subpacket's last sample), fitted run by run with
    OpenMuse.device_timing.place_samples. Where subpackets were lost the
    stream has a gap of the length the device clock measured.

    Steps:
      1. Order subpackets by device stamp (a stable sort, so ties keep their
         arrival order). The stamp is monotonic in arrival order in every
         new-firmware fixture; unlike the 8-bit per-TAG index it does not
         wrap, so it also orders subpackets across gaps, reconnects and
         input that is not in arrival order. The per-TAG index is used only
         to find runs (place_samples compares it modulo 256, so its wrap
         needs no unwrapping, and a restart after a reconnect ends a run).
      2. Drop exact repeats: the same TAG, subpkt_index and device stamp.
      3. Bring every subpacket to the stream width (the same width vote and
         EEG NaN-padding as make_timestamps; subpackets that cannot be
         padded are dropped).
      4. Split into blocks of consecutive subpackets with the same TAG, so
         that samples per subpacket and the per-TAG index are constant
         within a block (an EEG4/EEG8 or Optics4/8/16 preset switch starts a
         new block), and place each block's samples with place_samples.
         Battery/status subpackets (one sample each) take their stamp as is.
      5. Drop samples that are not later than every sample before them
         (place_samples' keep=False: a run that starts before the previous
         one ended), so times are strictly increasing.

    Parameters:
    -----------
    subpackets : List[Dict]
        Subpackets of one sensor type, as returned by parse_message.

    Returns:
    --------
    None if any subpacket has no device stamp (old firmware, whose
    pkt_coarse counts milliseconds). Otherwise (array, info):
        array : np.ndarray (n_samples, 1 + n_channels); column 0 is the
            device clock in seconds since the Unix epoch (float64). This is
            the headband's clock, not the host's: it is close to UTC only if
            the headband clock was set (data_new_firmware.txt is about 408
            days behind).
        info : dict with n_runs (gap-free runs), run_rate_hz (fitted rate of
            each run, NaN if too short), duplicates (subpackets dropped as
            repeats) and out_of_order_samples (samples dropped in step 5).
    """
    from .device_timing import place_samples, split_runs

    info = {"n_runs": 0, "run_rate_hz": [], "duplicates": 0, "out_of_order_samples": 0}
    if len(subpackets) == 0:
        return np.empty((0, 0)), info
    if any(s.get("device_time_ns") is None for s in subpackets):
        return None

    first_tag = subpackets[0].get("tag_byte")
    config = SENSORS.get(first_tag, {}) if first_tag else {}
    stream_sensor_type = config.get("type")
    default_n_samples = config.get("n_samples", 1)

    # 1-2. Order by device stamp, drop exact repeats.
    stamps = np.array([s["device_time_ns"] for s in subpackets], dtype=np.int64)
    ordered = []
    seen = set()
    for i in np.argsort(stamps, kind="stable"):
        subpkt = subpackets[i]
        key = (subpkt.get("tag_byte"), subpkt["subpkt_index"], subpkt["device_time_ns"])
        if key in seen:
            info["duplicates"] += 1
            continue
        seen.add(key)
        data = subpkt["data"]
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        ordered.append(
            {
                "tag_byte": subpkt.get("tag_byte"),
                "subpkt_index": subpkt["subpkt_index"],
                "device_time_ns": subpkt["device_time_ns"],
                "n_samples": subpkt.get("n_samples", default_n_samples),
                "data": data,
            }
        )

    # 3. Stream width and per-subpacket data.
    stream_width = _vote_stream_width(ordered, default_n_samples)
    usable = []
    n_malformed = n_padded = n_padded_samples = 0
    for subpkt in ordered:
        n_samples = subpkt["n_samples"]
        tag_config = SENSORS.get(subpkt["tag_byte"])
        data, padded = _fit_stream_width(
            subpkt["data"], n_samples, stream_width, stream_sensor_type
        )
        if (
            data is None
            or tag_config is None
            or data.shape[0] != n_samples
            or n_samples != tag_config["n_samples"]
        ):
            n_malformed += 1
            continue
        if padded:
            n_padded += 1
            n_padded_samples += n_samples
        subpkt["data"] = data
        usable.append(subpkt)

    if n_malformed or n_padded:
        warnings.warn(
            f"decode: {n_malformed} malformed subpacket(s) dropped and "
            f"{n_padded} narrower subpacket(s) NaN-padded while assembling "
            f"a {stream_width}-channel stream ({n_padded_samples} samples "
            "recovered).",
            RuntimeWarning,
            stacklevel=2,
        )
    if not usable:
        return np.empty((0, 0)), info

    # 4. Place samples block by block (one TAG per block).
    times = []
    tags = [s["tag_byte"] for s in usable]
    bounds = [0] + [i for i in range(1, len(usable)) if tags[i] != tags[i - 1]]
    bounds.append(len(usable))
    for a, b in zip(bounds[:-1], bounds[1:]):
        block = usable[a:b]
        tag_config = SENSORS[block[0]["tag_byte"]]
        n_per = tag_config["n_samples"]
        stamp_ns = np.array([s["device_time_ns"] for s in block], dtype=np.int64)
        index = np.array([s["subpkt_index"] for s in block], dtype=np.int64)
        if tag_config["type"] == "BATTERY":
            # One sample per subpacket: the stamp is the sample time.
            times.append(stamp_ns)
            run = split_runs(stamp_ns, index, 1e9 / tag_config["rate"])
            info["n_runs"] += int(run[-1]) + 1
        else:
            placement = place_samples(stamp_ns, index, n_per, tag_config["rate"])
            times.append(placement.t_ns)
            info["n_runs"] += placement.n_runs
            info["run_rate_hz"].extend(placement.run_rate_hz.tolist())

    t_ns = np.concatenate(times)
    data = np.concatenate([s["data"] for s in usable]).astype(np.float32, copy=False)

    # 5. Strictly increasing times across runs and blocks.
    keep = np.ones(len(t_ns), dtype=bool)
    keep[1:] = t_ns[1:] > np.maximum.accumulate(t_ns)[:-1]
    info["out_of_order_samples"] = int((~keep).sum())
    if info["duplicates"] or info["out_of_order_samples"]:
        warnings.warn(
            f"decode: device timestamps for {stream_sensor_type}: dropped "
            f"{info['duplicates']} repeated subpacket(s) and "
            f"{info['out_of_order_samples']} out-of-order sample(s).",
            RuntimeWarning,
            stacklevel=2,
        )

    times_col = (t_ns[keep] / 1e9).reshape(-1, 1)
    return np.hstack((times_col, data[keep])), info


TIMESTAMP_MODES = ("legacy", "device")


def decode_rawdata(
    messages: List[str], timestamps: str = "legacy"
) -> Dict[str, pd.DataFrame]:
    """
    Parse multiple messages and return organized data as Pandas DataFrames.

    This is the high-level convenience function that:
    1. Parses all messages (with timestamps)
    2. Combines data from all messages
    3. Converts to Pandas DataFrames

    Parameters:
    -----------
    messages : List[str]
        List of BLE message strings (one per line)
    timestamps : str
        How the "time" column is made:
        - "legacy" (default): make_timestamps. Seconds from the stream's
          first sample, counted at the nominal rate. Lost subpackets and BLE
          gaps do not show up as gaps.
        - "device": make_device_timestamps. Seconds on the headband's own
          clock (Unix-epoch-like, but device time, not UTC; the headband
          clock may not be set to wall time), from the per-subpacket device
          stamps, so gaps keep their real length and each run is spaced at
          its fitted, true rate. New firmware only: a stream without device
          stamps (old firmware) falls back to "legacy" with one
          RuntimeWarning. Each non-empty DataFrame then has
          attrs["timestamps"] ("device" or "legacy") and, for device time,
          attrs["n_runs"] (number of gap-free runs).

    Returns:
    --------
    Dict[str, pd.DataFrame] : Dictionary mapping sensor type to DataFrame
        Keys: "EEG", "ACCGYRO", "OPTICS", "BATTERY", "Unknown"
        Each DataFrame has columns: [time, channel_1, channel_2, ...]

    Example:
    --------
    >>> messages = load_messages("data.txt")
    >>> data = decode_rawdata(messages)
    >>> print(data["EEG"].shape)
    (1440, 5)  # 1440 samples x (time + 4 channels)
    >>> print(data["EEG"].columns)
    ['time', 'EEG_TP9', 'EEG_AF7', 'EEG_AF8', 'EEG_TP10']
    >>> print(data["ACCGYRO"].columns)
    ['time', 'ACC_X', 'ACC_Y', 'ACC_Z', 'GYRO_X', 'GYRO_Y', 'GYRO_Z']
    >>> print(data["OPTICS"].columns)  # For Optics4
    ['time', 'OPTICS_LI_NIR', 'OPTICS_RI_NIR', 'OPTICS_LI_IR', 'OPTICS_RI_IR']
    """
    import pandas as pd

    # Collect all subpackets from all messages
    all_subpackets = {
        key: [] for key in ["EEG", "ACCGYRO", "OPTICS", "BATTERY", "DRL", "Unknown"]
    }

    for message in messages:
        parsed = parse_message(message)
        for sensor_type, subpacket_list in parsed.items():
            all_subpackets[sensor_type].extend(subpacket_list)

    if timestamps not in TIMESTAMP_MODES:
        raise ValueError(
            f"timestamps must be one of {TIMESTAMP_MODES}, got {timestamps!r}"
        )

    # Add global timestamps
    all_arrays = {}
    attrs = {}
    fell_back = []
    for sensor_type, subpackets in all_subpackets.items():
        if timestamps == "device" and subpackets:
            device = make_device_timestamps(subpackets)
            if device is not None:
                all_arrays[sensor_type], info = device
                attrs[sensor_type] = {"timestamps": "device", "n_runs": info["n_runs"]}
                continue
            fell_back.append(sensor_type)
            attrs[sensor_type] = {"timestamps": "legacy"}
        array, _, _, _, _ = make_timestamps(subpackets)
        all_arrays[sensor_type] = array
    if fell_back:
        warnings.warn(
            "decode: no device clock stamps for "
            f"{', '.join(fell_back)} (old firmware counts the packet clock in "
            "milliseconds and its subpacket offsets are not sample stamps); "
            "these streams use legacy timestamps.",
            RuntimeWarning,
            stacklevel=2,
        )

    # Convert to DataFrames
    result = {}

    for sensor_type, data_array in all_arrays.items():
        if data_array.size == 0:
            # Empty DataFrame for this sensor type
            result[sensor_type] = pd.DataFrame()
            continue

        # Create column names based on sensor type
        n_cols = data_array.shape[1]

        if sensor_type == "EEG":
            n_channels = n_cols - 1
            columns = ["time", *select_eeg_channels(n_channels)]
        elif sensor_type == "ACCGYRO":
            columns = ["time", *ACCGYRO_CHANNELS]
        elif sensor_type == "OPTICS":
            n_channels = n_cols - 1
            columns = ["time", *select_optics_channels(n_channels)]
        elif sensor_type == "BATTERY":
            # Lower-case channel labels; first data column stays exactly
            # "battery_percent" for backward compatibility.
            columns = ["time", *(c.lower() for c in BATTERY_CHANNELS)]
        elif sensor_type == "DRL":
            columns = ["time", *DRL_CHANNELS]
        else:
            # Generic column names
            columns = ["time"] + [f"ch_{i+1}" for i in range(n_cols - 1)]

        result[sensor_type] = pd.DataFrame(data_array, columns=columns)
        if sensor_type in attrs:
            result[sensor_type].attrs.update(attrs[sensor_type])

    return result
