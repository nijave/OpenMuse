"""
Muse BLE to LSL Streaming
==========================

This module streams decoded Muse sensor data over Lab Streaming Layer (LSL) in real-time.
It handles BLE data reception, decoding, timestamp conversion, packet reordering, and
LSL transmission.

Streaming Architecture:
-----------------------
1. BLE packets arrive asynchronously via Bleak callbacks (_on_data)
2. Packets are decoded using parse_message() from decode.py
3. Device timestamps are converted to LSL time using a Stable Clock model
4. Samples are buffered to allow packet reordering
5. Buffer is periodically flushed: samples sorted by timestamp and pushed to LSL
6. LSL outlets broadcast data to any connected LSL clients (e.g., LabRecorder)

Timestamp Handling - Stable Clock Synchronization:
--------------------------------------------------
This version implements a "Stable Clock" synchronization engine designed to prevent
linear drift caused by Bluetooth buffer bloat (latency spikes).

1. **device_time** (from make_timestamps):
   - A t=0 relative timestamp based on the device's 256kHz crystal oscillator.
   - This clock is physically stable and accurate over short/medium durations.

   With ``timestamps="device"`` (``--timestamps device``, new firmware only)
   device_time comes instead from the headband's per-subpacket clock stamps
   (see _decode_device_time): seconds since the stream's first stamp, with
   BLE gaps kept and samples spaced at the tracked true rate.

2. **lsl_now** (from local_clock()):
   - The computer's LSL clock (arrival time). This is subject to network jitter
     and buffer bloat (asymmetric latency).

3. **Correction Model (Physics-Constrained RLS)**:
   - We fit a linear model: `lsl_time = offset + (slope * device_time)`
   - **Crucial Difference:** Unlike standard regression, we **constrain the slope**
     (clock speed) to remain near 1.0.
   - **Why?** Pure regression misinterprets buffer bloat (late packets) as the
     device clock "slowing down," causing runaway linear drift.
   - **Result:** The filter effectively tracks the *offset* (intercept) while
     ignoring temporary latency spikes, ensuring the LSL stream remains synchronized
     with the "fastest" packets (minimum latency envelope).

Packet Reordering Buffer - Critical Design Component:
------------------------------------------------------
**WHY BUFFERING IS NECESSARY:**

BLE transmission can REORDER entire messages (not just individual packets). Analysis shows:
- Some messages arrive out of order
- Device's timestamps are CORRECT (device clock is monotonic and accurate)
- But messages processed in arrival order → non-monotonic timestamps

**EXAMPLE:**
  Device captures:  Msg 17 (t=13711.801s) → Msg 16 (t=13711.811s)
  BLE transmits:    Msg 16 arrives first, then Msg 17 (OUT OF ORDER!)
  Without buffer:   Push [t=811, t=801, ...] → NON-MONOTONIC to LSL ✗
  With buffer:      Sort [t=801, t=811, ...] → MONOTONIC to LSL ✓

**BUFFER OPERATION:**

1. Samples held in buffer for FLUSH_INTERVAL seconds (default: 100ms)
2. When buffer time limit reached, all buffered samples are:
   - Concatenated across packets/messages
   - **Sorted by device timestamp** (preserves device timing, corrects arrival order)
   - **Timestamps already in LSL time domain** (mapped via ConstrainedRLSClock)
   - Pushed as a single chunk to LSL
3. LSL receives samples in correct temporal order with device timing preserved

**BUFFER FLUSH TRIGGERS:**
- Time threshold: FLUSH_INTERVAL seconds elapsed since last flush
- Size threshold: MAX_BUFFER_PACKETS accumulated (safety limit)
- End of stream: Final flush when disconnecting

**BUFFER SIZE RATIONALE:**
- Original: 80ms (insufficient for ~90ms delays observed in data)
- Previous: 250ms (captures nearly all out-of-order messages)
- Previous: 200ms (balanced low latency with high temporal ordering)
- Current: 100ms (optimized for low latency based on empirical analysis)
- Analysis of 343k+ messages shows p99 arrival delay is ~90ms
- Trade-off: Latency (100ms delay) vs. rare non-monotonic samples (<1%)
- For recording quality: pyxdf dejittering handles any rare non-monotonic samples

Timestamp Quality & Device Timing Preservation:
------------------------------------------------
**MONOTONICITY:**

The decode.py output may show some non-monotonic timestamps, which might reflect
BLE message arrival order, NOT device timing errors. The timestamp VALUES are
correct and preserve the device's accurate 256 kHz clock timing.

**PIPELINE FLOW:**
  decode.py:  Processes messages in arrival order → some might be non-monotonic
              ↓ (but timestamp values preserve device timing)
  stream.py:  Sorts by device timestamp → 0% non-monotonic ✓
              ↓ (restores correct temporal order)
  LSL/XDF:    Monotonic timestamps with device timing preserved ✓

**DEVICE TIMING ACCURACY:**
- Device uses 256 kHz internal clock (accurate, monotonic)
- All subpackets within a message share same pkt_time (verified empirically)
- decode.py uses base_time + sequential offsets (preserves device timing)
- Intervals between samples match device's actual sampling rate (256 Hz, 52 Hz, etc.)
- This pipeline preserves device timing perfectly while handling BLE reordering

**VERIFICATION:**

When loading XDF files with pyxdf:
- Use dejitter_timestamps=False for actual timestamp quality

LSL Stream Configuration:
-------------------------
Five LSL streams are created:
- Muse_EEG: 8 channels at 256 Hz (EEG + AUX)
- Muse_ACCGYRO: 6 channels at 52 Hz (accelerometer + gyroscope)
- Muse_OPTICS: 16 channels at 64 Hz (PPG sensors)
- Muse_BATTERY: 10 channels at 1 Hz (battery/status fields)
- Muse_DRL: 2 channels at 32 Hz (DRL/REF electrode pair)

Each stream includes:
- Channel labels (from decode.py)
- Nominal sampling rate (declared device rate)
- Data type (float32)
- Manufacturer metadata

Optional Raw Data Logging:
----------------------
If the 'record' parameter is provided, all raw BLE packets are logged to a text file
in the same format as the 'record' command:
- ISO8601 UTC timestamp
- Characteristic UUID
- Hex payload
- This is useful for verification and offline analysis/re-parsing.

"""

import asyncio
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, TextIO, Tuple, Union

import bleak
import numpy as np
from bleak.exc import BleakError
from mne_lsl.lsl import StreamInfo, StreamOutlet, local_clock

from .clocks import (
    AdaptiveOffsetClock,
    ConstrainedRLSClock,
    RobustOffsetClock,
    StandardRLSClock,
    WindowedRegressionClock,
)
from .decode import (
    ACCGYRO_CHANNELS,
    BATTERY_CHANNELS,
    DRL_CHANNELS,
    SENSORS,
    make_timestamps,
    parse_message,
    select_eeg_channels,
    select_optics_channels,
)
from .adapter import resolve_adapter
from .device_timing import LiveRunPlacer
from .battery import BatteryEstimator, battery_status_fields
from .muse import MuseS
from .status import StatusWriter, status_path_for_device
from .utils import configure_lsl_api_cfg, get_utc_timestamp

MAX_BUFFER_PACKETS = 26  # ~100ms capacity for 256Hz
FLUSH_INTERVAL = 0.1  # 100ms jitter buffer

CLOCKS = {
    "adaptive": AdaptiveOffsetClock,
    "constrained": ConstrainedRLSClock,
    "robust": RobustOffsetClock,
    "standard": StandardRLSClock,
    "windowed": WindowedRegressionClock,  # Default 30s window
    "windowed2": (WindowedRegressionClock, 2.0),
    "windowed5": (WindowedRegressionClock, 5.0),
    "windowed10": (WindowedRegressionClock, 10.0),
    "windowed15": (WindowedRegressionClock, 15.0),
    "windowed30": (WindowedRegressionClock, 30.0),
    "windowed45": (WindowedRegressionClock, 45.0),
    "windowed60": (WindowedRegressionClock, 60.0),
}


@dataclass
class SensorStream:
    """Holds the LSL outlet and a buffer for a single sensor stream."""

    outlet: StreamOutlet
    clock: Union[
        AdaptiveOffsetClock,
        ConstrainedRLSClock,
        RobustOffsetClock,
        StandardRLSClock,
        WindowedRegressionClock,
    ]
    buffer: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    # Track state for make_timestamps
    base_time: Optional[float] = None
    wrap_offset: int = 0
    last_abs_tick: int = 0
    sample_counter: int = 0
    last_update_device_time: float = -1.0

    # Device-clock timestamps (timestamps="device"; see _decode_device_time)
    timestamps: str = "legacy"
    placers: Dict[int, LiveRunPlacer] = field(default_factory=dict)  # per TAG
    device_origin_ns: Optional[int] = None  # device time that maps to 0.0
    device_fallback: bool = False  # no device stamps: legacy from then on


def create_stream_outlet(
    sensor_type: str,
    n_channels: int,
    device_name: str,
    device_id: str,
    clock_model: str,
    timestamps: str = "legacy",
) -> SensorStream:
    """Create an LSL outlet for a specific sensor stream."""
    if sensor_type == "EEG":
        ch_names = select_eeg_channels(n_channels)
        sfreq = 256.0
        stype = "EEG"
        source_id = f"{device_id}_eeg"
    elif sensor_type == "ACCGYRO":
        ch_names = list(ACCGYRO_CHANNELS)
        sfreq = 52.0
        stype = "ACCGYRO"
        source_id = f"{device_id}_accgyro"
    elif sensor_type == "OPTICS":
        ch_names = select_optics_channels(n_channels)
        sfreq = 64.0
        stype = "PPG"
        source_id = f"{device_id}_optics"
    elif sensor_type == "BATTERY":
        ch_names = list(BATTERY_CHANNELS)
        sfreq = 1.0  # Both 0x88 and 0x98 status sequences advance once per second.
        stype = "Battery"
        source_id = f"{device_id}_battery"
    elif sensor_type == "DRL":
        ch_names = list(DRL_CHANNELS)
        sfreq = 32.0
        stype = "DRL"
        source_id = f"{device_id}_drl"
    else:
        raise ValueError(f"Unknown sensor type: {sensor_type}")

    info = StreamInfo(
        name=f"Muse-{sensor_type} ({device_id})",
        stype=stype,
        n_channels=len(ch_names),
        sfreq=sfreq,
        dtype="float32",
        source_id=source_id,
    )
    desc = info.desc
    desc.append_child_value("manufacturer", "Muse")
    desc.append_child_value("model", "MuseS")
    desc.append_child_value("device", device_name)
    channels = desc.append_child("channels")
    for ch_name in ch_names:
        channels.append_child("channel").append_child_value("label", ch_name)

    clock_entry = CLOCKS.get(clock_model, AdaptiveOffsetClock)
    # Handle tuple entries (class, window_len) for windowed variants
    if isinstance(clock_entry, tuple):
        clock_class, window_len = clock_entry
        clock_instance = clock_class(window_len_sec=window_len)
    else:
        clock_instance = clock_entry()
    return SensorStream(
        outlet=StreamOutlet(info), clock=clock_instance, timestamps=timestamps
    )


def _decode_device_time(
    sensor_type: str,
    pkt_list: List[dict],
    stream: SensorStream,
    verbose: bool = True,
) -> Optional[np.ndarray]:
    """
    Decode subpackets with sample times from the device clock (opt-in).

    The live counterpart of decode_rawdata(timestamps="device"). Each
    subpacket's device stamp is the time of its last sample; a per-TAG
    LiveRunPlacer spaces the samples at the tracked sampling period and
    starts a new run where the per-TAG index skips or the stamp jumps, so
    lost subpackets leave a gap of the right length instead of being closed
    up. Times are returned in seconds relative to the first device stamp of
    this stream (stream.device_origin_ns), which keeps the numbers as small
    as legacy device_time for the clock models; the clock models then map
    them to LSL time as usual.

    Subpackets stamped at or before the last accepted one of their TAG are
    dropped (repeats, or stale leftovers). Narrower subpackets are
    NaN-padded to the outlet's channel count, wider ones dropped.

    Returns None, after one RuntimeWarning per stream, if the subpackets
    have no device stamps (old firmware): the caller then uses legacy
    make_timestamps for this stream from here on.
    """
    if any(pkt.get("device_time_ns") is None for pkt in pkt_list):
        stream.device_fallback = True
        warnings.warn(
            f"[{sensor_type}] no device clock stamps (old firmware); "
            "using legacy timestamps for this stream.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    expected_channels = stream.outlet.n_channels
    times = []
    rows = []
    for pkt in sorted(pkt_list, key=lambda p: p["device_time_ns"]):
        tag = pkt["tag_byte"]
        placer = stream.placers.get(tag)
        if placer is None:
            config = SENSORS[tag]
            placer = LiveRunPlacer(config["n_samples"], config["rate"])
            stream.placers[tag] = placer
        t_ns = placer.place(pkt["device_time_ns"], pkt["subpkt_index"])
        if t_ns is None:
            continue

        data = pkt["data"]
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        width = data.shape[1]
        if width != expected_channels:
            if width > expected_channels:
                if verbose:
                    print(
                        f"[{sensor_type}] Skipping packet with {width} channels "
                        f"(tag={hex(tag)}), expected {expected_channels}"
                    )
                continue
            if verbose:
                print(
                    f"[{sensor_type}] Padding packet with {width} channels "
                    f"(tag={hex(tag)}) to {expected_channels} channels "
                    "(filling with NaN)"
                )
            padded = np.full((data.shape[0], expected_channels), np.nan)
            padded[:, :width] = data
            data = padded

        if stream.device_origin_ns is None:
            stream.device_origin_ns = int(pkt["device_time_ns"])
        times.append((t_ns - stream.device_origin_ns) / 1e9)
        rows.append(data)

    if not times:
        return np.empty((0, 1 + expected_channels))
    return np.column_stack((np.concatenate(times), np.concatenate(rows)))


def _decode_with_channel_padding(
    sensor_type: str,
    pkt_list: List[dict],
    stream: SensorStream,
    verbose: bool = True,
) -> Tuple[np.ndarray, SensorStream]:
    """
    Decode packets and handle channel count mismatches by padding with NaN.

    This handles rare cases where Muse devices send packets with different TAG bytes
    than expected (e.g., 0x11 EEG4 vs 0x12 EEG8, or 0x34/0x35/0x36 for OPTICS).
    Instead of dropping mismatched packets, we preserve the available channels and
    pad the missing channels with NaN.

    Parameters
    ----------
    sensor_type : str
        Sensor type identifier (EEG, ACCGYRO, OPTICS, BATTERY)
    pkt_list : List[dict]
        List of decoded packet dictionaries from parse_message()
    stream : SensorStream
        The sensor stream object containing outlet and timestamp state
    verbose : bool
        Whether to print warnings for mismatched packets

    Returns
    -------
    Tuple[np.ndarray, SensorStream]
        Decoded data array (timestamps + channels) and updated stream object
    """
    if stream.timestamps == "device" and not stream.device_fallback:
        array = _decode_device_time(sensor_type, pkt_list, stream, verbose)
        if array is not None:
            return array, stream

    expected_channels = stream.outlet.n_channels

    # Separate packets by channel count
    matching_pkts = []
    mismatched_pkts = []  # (pkt, actual_channels)

    for pkt in pkt_list:
        pkt_channels = pkt.get("n_channels")
        if pkt_channels == expected_channels:
            matching_pkts.append(pkt)
        else:
            mismatched_pkts.append((pkt, pkt_channels))

    result_array = np.empty((0, 1 + expected_channels))

    # Process matching packets normally
    if matching_pkts:
        current_state = (
            stream.base_time,
            stream.wrap_offset,
            stream.last_abs_tick,
            stream.sample_counter,
        )
        array, base_time, wrap_offset, last_abs_tick, sample_counter = make_timestamps(
            matching_pkts, *current_state
        )
        result_array = array
        stream.base_time = base_time
        stream.wrap_offset = wrap_offset
        stream.last_abs_tick = last_abs_tick
        stream.sample_counter = sample_counter

    # Process mismatched packets: pad with NaN to preserve available data
    for pkt, actual_channels in mismatched_pkts:
        if verbose:
            tag_hex = hex(pkt.get("tag_byte", 0))
            print(
                f"[{sensor_type}] Padding packet with {actual_channels} channels "
                f"(tag={tag_hex}) to {expected_channels} channels (filling with NaN)"
            )

        current_state = (
            stream.base_time,
            stream.wrap_offset,
            stream.last_abs_tick,
            stream.sample_counter,
        )
        mismatch_array, base_time, wrap_offset, last_abs_tick, sample_counter = (
            make_timestamps([pkt], *current_state)
        )

        if mismatch_array.size > 0:
            n_samples = mismatch_array.shape[0]
            # Create padded array: timestamp + expected_channels
            padded = np.full(
                (n_samples, 1 + expected_channels), np.nan, dtype=np.float64
            )
            padded[:, 0] = mismatch_array[:, 0]  # Copy timestamp
            padded[:, 1 : actual_channels + 1] = mismatch_array[:, 1:]  # Copy channels

            # Merge with existing data
            if result_array.size > 0:
                result_array = np.vstack([result_array, padded])
            else:
                result_array = padded

        stream.base_time = base_time
        stream.wrap_offset = wrap_offset
        stream.last_abs_tick = last_abs_tick
        stream.sample_counter = sample_counter

    return result_array, stream


class StreamDisconnected(Exception):
    """Raised when the BLE link to the device is lost while streaming."""


# A reconnect attempt that streamed successfully for at least this long
# restores the reconnect budget (see _stream_async_with_reconnect).
_RECONNECT_RESET_SECONDS = 30.0

# Connected but no data received for this long: warn, and report the
# "stalled" state in the status file.
_DATA_GAP_SECONDS = 5.0


async def _stream_async(
    address: str,
    preset: str,
    duration: Optional[float] = None,
    raw_data_file: Optional[TextIO] = None,
    verbose: bool = True,
    clock_model: str = "windowed",
    sensors: Optional[List[str]] = None,
    streams: Optional[Dict[str, SensorStream]] = None,
    status: Optional[StatusWriter] = None,
    adapter: Optional[str] = None,
    timestamps: str = "legacy",
):
    """Asynchronous context for BLE connection and LSL streaming.

    Parameters
    ----------
    sensors : Optional[List[str]]
        List of sensor types to stream. If None, streams all sensors.
        Valid values: "EEG", "ACCGYRO", "OPTICS", "BATTERY"
    streams : Optional[Dict[str, SensorStream]]
        Pre-existing sensor streams (LSL outlets + clock state) to reuse,
        allowing outlets to survive across reconnect attempts. If None,
        a fresh dict is created and outlets are created lazily on data.
    status : Optional[StatusWriter]
        Optional status-file writer; updated on state transitions and
        periodically while streaming. No effect when None.
    adapter : Optional[str]
        BlueZ adapter selection (see OpenMuse.adapter): comma-separated
        MACs and/or hciN names, resolved at each call. None or empty uses
        the BlueZ default adapter.
    timestamps : str
        "legacy" (default) or "device": how each sample's device time is
        made before the clock model maps it to LSL time (see
        _decode_device_time).

    Raises
    ------
    StreamDisconnected
        If the BLE link is lost before the duration elapses. Buffering is
        flushed before raising, so no received samples are lost.
    """

    # Default to all sensors if not specified
    if sensors is None:
        sensors = ["EEG", "ACCGYRO", "OPTICS", "BATTERY", "DRL"]
    else:
        # Normalize to uppercase
        sensors = [s.upper() for s in sensors]

    # --- Stream State ---
    if streams is None:
        streams = {}
    last_flush_time = 0.0
    samples_sent = {"EEG": 0, "ACCGYRO": 0, "OPTICS": 0, "BATTERY": 0, "DRL": 0}
    start_time = 0.0
    last_data_time = 0.0  # Track when data was last received
    data_timeout_warned = False  # Only warn once per timeout period
    # Smoothed battery voltage for the time-left estimate; a new connection
    # starts a fresh window (the headband may have been on the charger).
    battery_estimator = BatteryEstimator()

    def _queue_samples(sensor_type: str, data_array: np.ndarray, lsl_now: float):
        """
        Map timestamps and buffer samples.
        """
        if data_array.size == 0 or data_array.ndim != 2 or data_array.shape[1] < 2:
            return

        stream = streams.get(sensor_type)
        if stream is None:
            return

        # Extract device timestamps
        device_times = data_array[:, 0]
        samples = data_array[:, 1:]

        # --- Validate Channel Count (Safety Check) ---
        # Primary filtering happens in _on_data before make_timestamps.
        # This check catches any edge cases that slip through.
        expected_channels = stream.outlet.n_channels
        if samples.shape[1] != expected_channels:
            if verbose:
                print(
                    f"[{sensor_type}] Safety check: skipping packet with mismatched channel count: "
                    f"got {samples.shape[1]}, expected {expected_channels}"
                )
            return

        # --- Update Clock Model ---
        # We update the clock using the *latest* packet in this chunk
        last_device_time = device_times[-1]

        # Always update clock - even late-arriving packets provide valid latency information
        # The clock models use robust estimation (percentiles, windowed regression) that
        # naturally handle out-of-order arrivals without being destabilized by them.
        stream.clock.update(last_device_time, lsl_now)

        # Track highest device time seen (for monitoring, not for filtering updates)
        if last_device_time > stream.last_update_device_time:
            stream.last_update_device_time = last_device_time

        # --- Map Timestamps ---
        # Transform the entire chunk using the current stable model
        lsl_timestamps = stream.clock.map_time(device_times)

        # Add to buffer
        stream.buffer.append((lsl_timestamps, samples))

        # Capture the latest battery values (percent, gauge time to empty,
        # voltage, current) and the voltage-based time-left estimate for the
        # status file; see OpenMuse.battery.
        if sensor_type == "BATTERY" and status is not None:
            if samples.shape[1] == len(BATTERY_CHANNELS):
                status.update(
                    **battery_status_fields(
                        battery_estimator, samples, time.monotonic()
                    )
                )

    def _flush_buffer():
        """Sort and push all buffered samples to LSL."""
        nonlocal last_flush_time, samples_sent  # noqa: F824
        last_flush_time = time.monotonic()

        for sensor_type, stream in streams.items():
            if not stream.buffer:
                continue

            # Concatenate all buffered samples
            all_timestamps = np.concatenate([ts for ts, _ in stream.buffer])
            all_samples = np.concatenate([s for _, s in stream.buffer])
            stream.buffer.clear()

            # Sort by LSL timestamp to correct BLE packet reordering
            sort_indices = np.argsort(all_timestamps)
            sorted_timestamps = all_timestamps[sort_indices]
            sorted_data = all_samples[sort_indices, :]

            # Push chunk
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message=".*A single sample is pushed.*"
                    )
                    stream.outlet.push_chunk(
                        x=sorted_data.astype(np.float32, copy=False),
                        timestamp=sorted_timestamps.astype(np.float64, copy=False),
                        pushThrough=True,
                    )
                samples_sent[sensor_type] += len(sorted_data)
            except Exception as e:
                if verbose:
                    print(f"Error pushing LSL chunk for {sensor_type}: {e}")

    def _on_data(sender, data: bytearray):
        """Main data callback from Bleak."""
        nonlocal last_data_time, data_timeout_warned
        last_data_time = time.monotonic()
        data_timeout_warned = False  # Reset warning flag when data arrives

        ts = get_utc_timestamp()
        uuid_str = str(sender.uuid) if hasattr(sender, "uuid") else str(sender)
        message = f"{ts}\t{uuid_str}\t{data.hex()}"

        if raw_data_file:
            raw_data_file.write(message + "\n")

        subpackets = parse_message(message)
        decoded: Dict[str, np.ndarray] = {}

        # Ensure streams exist (only for requested sensor types)
        for sensor_type, pkt_list in subpackets.items():
            if pkt_list and sensor_type not in streams and sensor_type in sensors:
                n_channels = pkt_list[0].get("n_channels")
                if n_channels:
                    streams[sensor_type] = create_stream_outlet(
                        sensor_type,
                        n_channels,
                        client.name,
                        address,
                        clock_model,
                        timestamps,
                    )

        # Decode & Make Timestamps (Relative Device Time)
        for sensor_type, pkt_list in subpackets.items():
            stream = streams.get(sensor_type)
            if stream:
                array, stream = _decode_with_channel_padding(
                    sensor_type, pkt_list, stream, verbose
                )
                if array.size > 0:
                    decoded[sensor_type] = array

        # Get 'now' for clock sync
        lsl_now = local_clock()

        # Queue samples
        for sensor_type in ["EEG", "ACCGYRO", "OPTICS", "BATTERY", "DRL"]:
            sensor_data = decoded.get(sensor_type, np.empty((0, 0)))
            if sensor_data.size > 0:
                _queue_samples(sensor_type, sensor_data, lsl_now)

        # Flush trigger
        should_flush = (time.monotonic() - last_flush_time > FLUSH_INTERVAL) or any(
            len(s.buffer) > MAX_BUFFER_PACKETS for s in streams.values()
        )
        if should_flush:
            _flush_buffer()

    # --- Connection ---
    if verbose:
        print(f"Connecting to {address}...")

    if status is not None:
        # The last estimate may predate a charge; report none until new
        # battery records arrive on this connection.
        status.update(state="connecting", connected=False,
                      battery_time_remaining_h=None)
        status.write()

    client_kwargs = {}
    adapter_name = await resolve_adapter(adapter)
    if adapter_name is not None:
        if verbose:
            print(f"Using Bluetooth adapter {adapter_name}")
        client_kwargs["bluez"] = {"adapter": adapter_name}

    async with bleak.BleakClient(address, timeout=15.0, **client_kwargs) as client:
        if verbose:
            print(f"Connected. Device: {client.name}")
            print(f"Streaming sensors: {', '.join(sensors)}")

        start_time = time.monotonic()
        data_callbacks = {uuid: _on_data for uuid in MuseS.DATA_CHARACTERISTICS}
        firmware = await MuseS.connect_and_initialize(
            client, preset, data_callbacks, verbose=verbose
        )

        if status is not None:
            status.update(
                state="streaming",
                connected=True,
                device_name=client.name,
                firmware=firmware,
                connect_count=status.data["connect_count"] + 1,
            )
            status.write()

        if verbose:
            print("Streaming data... (Press Ctrl+C to stop)")

        link_lost = False
        while True:
            await asyncio.sleep(0.5)
            elapsed = time.monotonic() - start_time

            # Check for data timeout (no data received for 5+ seconds)
            if last_data_time > 0:  # Only check after first data received
                data_gap = time.monotonic() - last_data_time
                if data_gap > _DATA_GAP_SECONDS and not data_timeout_warned:
                    if verbose:
                        print(
                            f"[{address}] WARNING: No data received for {data_gap:.1f}s "
                            f"(connection may be stalled)"
                        )
                    data_timeout_warned = True

            # Periodic status update (rate-limited by the writer interval)
            if status is not None:
                if last_data_time > 0:
                    data_gap = time.monotonic() - last_data_time
                    status.update(last_data_age_s=data_gap)
                    if data_gap > _DATA_GAP_SECONDS:
                        state = "stalled"
                        # The headband sends nothing while it charges, so a
                        # stall may be a charge: drop the time-left estimate.
                        status.update(battery_time_remaining_h=None)
                    else:
                        state = "streaming"
                else:
                    state = "streaming"
                status.update(state=state, connected=True, samples=dict(samples_sent))
                status.maybe_write()

            if duration and elapsed > duration:
                if verbose:
                    print(f"[{address}] Duration limit reached ({duration}s)")
                break
            if not client.is_connected:
                if verbose:
                    print(f"[{address}] WARNING: BLE disconnected after {elapsed:.1f}s")
                link_lost = True
                break

        # Final flush and summary
        _flush_buffer()

        if verbose:
            total_samples = sum(samples_sent.values())
            elapsed = time.monotonic() - start_time
            print(f"[{address}] Stream stopped after {elapsed:.1f}s")
            print(f"[{address}] Total samples sent: {samples_sent}")

        if link_lost:
            raise StreamDisconnected(
                f"BLE link to {address} lost after {elapsed:.1f}s"
            )


async def _stream_async_with_reconnect(
    address: str,
    preset: str,
    duration: Optional[float] = None,
    raw_data_file: Optional[TextIO] = None,
    verbose: bool = True,
    clock_model: str = "windowed",
    sensors: Optional[List[str]] = None,
    *,
    auto_reconnect: bool = False,
    reconnect_attempts: int = 5,
    reconnect_delay: float = 3.0,
    status: Optional[StatusWriter] = None,
    adapter: Optional[str] = None,
    timestamps: str = "legacy",
):
    """Run _stream_async once, or retry across BLE link losses if enabled.

    Without auto_reconnect this is a single, behaviourally identical call to
    _stream_async. With auto_reconnect, a lost link (StreamDisconnected, or a
    BleakError/OSError/TimeoutError while connecting or streaming) is retried
    until `reconnect_attempts` consecutive failed attempts are exhausted; the
    counter resets after any attempt that streamed for >= 30 s. `duration` is
    shared across attempts: each retry gets the remaining time. A clean end
    (duration elapsed, or caller cancel) always returns immediately — Ctrl+C
    (asyncio.CancelledError) is never retried.

    LSL outlets and clock state are reused across reconnect attempts so that
    downstream consumers see one continuous stream.

    If `status` is given, the state machine of the status file is driven here:
    "connecting" before each attempt, "reconnecting" while waiting to retry,
    "failed" when the attempt budget is exhausted (or a stream-ending error
    occurs without reconnect), and "stopped" on a clean end. The per-attempt
    details (device info, battery, samples, data age) are written by
    _stream_async itself.
    """
    if not auto_reconnect:
        # Default path: identical to the pre-reconnect behaviour, where a lost
        # link ended the stream quietly (the warning is printed inside
        # _stream_async) instead of surfacing as an error.
        try:
            await _stream_async(
                address,
                preset,
                duration,
                raw_data_file,
                verbose,
                clock_model,
                sensors,
                status=status,
                adapter=adapter,
                timestamps=timestamps,
            )
            if status is not None:
                status.update(state="stopped", connected=False)
                status.write()
        except StreamDisconnected as e:
            if status is not None:
                reason = str(e) or f"{type(e).__name__}: {e}"
                status.update(state="failed", connected=False, last_error=reason)
                status.write()
        return

    streams: Dict[str, SensorStream] = {}
    stream_start = time.monotonic()
    failed_attempts = 0

    while True:
        remaining: Optional[float] = None
        if duration is not None:
            remaining = duration - (time.monotonic() - stream_start)
            if remaining <= 0:
                if status is not None:
                    status.update(state="stopped", connected=False)
                    status.write()
                return
        if status is not None:
            status.update(
                state="connecting", connected=False, failed_attempts=failed_attempts
            )
            status.write()
        attempt_start = time.monotonic()
        try:
            await _stream_async(
                address,
                preset,
                remaining,
                raw_data_file,
                verbose,
                clock_model,
                sensors,
                streams=streams,
                status=status,
                adapter=adapter,
                timestamps=timestamps,
            )
            # Clean end: duration elapsed (or caller cancelled). Never retry.
            if status is not None:
                status.update(state="stopped", connected=False)
                status.write()
            return
        except asyncio.CancelledError:
            # Caller cancel (e.g. Ctrl+C) is treated as a clean end.
            if status is not None:
                status.update(state="stopped", connected=False)
                status.write()
            raise
        except (StreamDisconnected, BleakError, OSError, asyncio.TimeoutError) as e:
            reason = str(e) or f"{type(e).__name__}: {e}"
            if status is not None:
                status.update(last_error=reason)
            ran = time.monotonic() - attempt_start
            if ran >= _RECONNECT_RESET_SECONDS:
                # Link was healthy for a substantial stretch: restore budget.
                failed_attempts = 0
                attempt_number = 1
            else:
                failed_attempts += 1
                attempt_number = failed_attempts
            if status is not None:
                status.update(failed_attempts=failed_attempts)
            if failed_attempts >= reconnect_attempts:
                if status is not None:
                    status.update(state="failed", connected=False)
                    status.write()
                if verbose:
                    print(
                        f"[{address}] Connection lost ({reason}); giving up after "
                        f"{failed_attempts} failed attempt(s)"
                    )
                raise
            if status is not None:
                status.update(state="reconnecting", connected=False)
                status.write()
            if verbose:
                print(
                    f"[{address}] Connection lost ({reason}): reconnecting in "
                    f"{reconnect_delay:.1f}s (attempt {attempt_number}/"
                    f"{reconnect_attempts})"
                )
            await asyncio.sleep(reconnect_delay)


def stream(
    address: Union[str, List[str]],
    preset: str = "p1041",
    duration: Optional[float] = None,
    record: Union[bool, str] = False,
    verbose: bool = True,
    clock: str = "windowed",
    sensors: Optional[List[str]] = None,
    auto_reconnect: bool = False,
    reconnect_attempts: int = 5,
    reconnect_delay: float = 3.0,
    status_file: Optional[str] = None,
    status_interval: float = 5.0,
    adapter: Optional[str] = None,
    timestamps: str = "legacy",
) -> None:
    """
    Stream decoded EEG and accelerometer/gyroscope data over LSL.
    Supports streaming from a single device (str) or multiple devices (List[str]) in parallel.

    When streaming multiple devices, if `record` is a string (filename), the device address
    will be appended to the filename to avoid collisions.
    If `status_file` is given, a JSON status file is written for each device (with the
    address inserted before the extension when streaming multiple devices).

    Parameters
    ----------
    sensors : Optional[List[str]]
        List of sensor types to stream. If None, streams all sensors (EEG, ACCGYRO, OPTICS, BATTERY).
        Valid values: \"EEG\", \"ACCGYRO\", \"OPTICS\", \"BATTERY\".
    adapter : Optional[str]
        Linux/BlueZ only: comma-separated controller MACs and/or hciN names;
        the first one present is used (see OpenMuse.adapter). None or empty
        uses the BlueZ default adapter.
    timestamps : str
        "legacy" (default): sample times counted from the stream start at the
        nominal rate, so BLE gaps are closed up. "device" (new firmware
        only): sample times from the headband's per-subpacket clock stamps,
        so lost subpackets leave a gap of the right length and samples are
        spaced at the tracked true rate. Streams without device stamps (old
        firmware) fall back to "legacy" with a warning. Either way the clock
        model then maps device time to LSL time.
    """
    if timestamps not in ("legacy", "device"):
        raise ValueError(f"timestamps must be 'legacy' or 'device', got {timestamps!r}")
    configure_lsl_api_cfg()

    addresses = [address] if isinstance(address, str) else address
    # Remove duplicates if any
    addresses = list(set(addresses))

    tasks = []
    file_handles = []
    status_writers = []

    async def run_multistream():
        if verbose:
            print(f"Starting stream for {len(addresses)} device(s)...")

        for addr in addresses:
            raw_data_file = None

            status_writer = None
            if status_file:
                # One status file per device; insert the sanitized address
                # before the extension when streaming multiple devices.
                status_path = (
                    status_file
                    if len(addresses) == 1
                    else status_path_for_device(status_file, addr)
                )
                status_writer = StatusWriter(
                    status_path,
                    address=addr,
                    preset=preset,
                    interval=status_interval,
                )
                status_writers.append(status_writer)

            if record:
                # Generate unique filename for this device
                # Sanitize address for filename
                sanitized_addr = addr.replace(":", "").replace("-", "")
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                if isinstance(record, str):
                    if len(addresses) > 1:
                        # Insert address into provided filename
                        if "." in record:
                            parts = record.rsplit(".", 1)
                            filename = f"{parts[0]}_{sanitized_addr}.{parts[1]}"
                        else:
                            filename = f"{record}_{sanitized_addr}"
                    else:
                        filename = record
                else:
                    # Default filename format
                    filename = f"rawdata_stream_{sanitized_addr}_{timestamp}.txt"

                try:
                    f = open(filename, "w", encoding="utf-8")
                    file_handles.append(f)
                    raw_data_file = f
                    if status_writer is not None:
                        status_writer.update(record_file=filename)
                    if verbose:
                        print(f"Recording raw data for {addr} to {filename}")
                except IOError as e:
                    print(f"Warning: Could not open file for recording {addr}: {e}")

            # Create task for this device
            tasks.append(
                _stream_async_with_reconnect(
                    addr,
                    preset,
                    duration,
                    raw_data_file,
                    verbose,
                    clock,
                    sensors,
                    auto_reconnect=auto_reconnect,
                    reconnect_attempts=reconnect_attempts,
                    reconnect_delay=reconnect_delay,
                    status=status_writer,
                    adapter=adapter,
                    timestamps=timestamps,
                )
            )

        # Run all streams concurrently
        await asyncio.gather(*tasks, return_exceptions=False)

    def _mark_status_failed(error):
        reason = str(error) or f"{type(error).__name__}: {error}"
        for w in status_writers:
            if w.data["state"] not in ("stopped", "failed"):
                w.update(state="failed", connected=False, last_error=reason)
                w.write()

    try:
        asyncio.run(run_multistream())
    except KeyboardInterrupt:
        if verbose:
            print("Streaming stopped by user.")
        for w in status_writers:
            if w.data["state"] not in ("stopped", "failed"):
                w.update(state="stopped", connected=False)
                w.write()
    except BleakError as e:
        print(f"BLEAK Error: {e}")
        _mark_status_failed(e)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        _mark_status_failed(e)
    finally:
        for f in file_handles:
            try:
                f.close()
            except Exception:
                pass
