from __future__ import annotations

import threading
import time
from typing import List, Optional

import numpy as np

from .base import AcquisitionState, ChannelInfo, RingBuffer, SignalSource, SourceDescriptor


class SimulatedSignalSource(SignalSource):
    """Built-in synthetic signal generator (fallback, no BrainFlow dependency).

    Generates deterministic multi-channel signals composed of sinusoids + noise.
    This is NOT biological data. It exists only to exercise the NSC pipeline
    when BrainFlow is unavailable.

    Output layout (n_rows = n_channels + 2): channel rows followed by a timestamp
    row and a marker row.
    """

    source_type = "synthetic_nsc"
    name = "NSC Simulated Signal (fallback)"

    def __init__(
        self,
        sampling_rate_hz: int = 250,
        n_channels: int = 8,
        ring_capacity: int = 2500,
        block_size: int = 25,
    ):
        super().__init__()
        if sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be positive")
        if n_channels <= 0:
            raise ValueError("n_channels must be positive")
        self._sr = int(sampling_rate_hz)
        self._n_channels = int(n_channels)
        self._ring_capacity = int(ring_capacity)
        self._block_size = int(block_size)
        self._timestamp_row = self._n_channels
        self._marker_row = self._n_channels + 1
        self._num_rows = self._n_channels + 2
        self._ring = RingBuffer(self._num_rows, self._ring_capacity)
        self._record_chunks: List[np.ndarray] = []
        self._record_lock = threading.Lock()
        self._record_samples = 0
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._marker_lock = threading.Lock()
        self._pending_marker = 0.0
        self._sample_index = 0
        self._t0 = None
        self._rng = np.random.default_rng(42)  # deterministic for reproducibility

    def descriptor(self) -> SourceDescriptor:
        names = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8",
                 "F5", "F7", "F3", "F1", "F2", "F4", "F6", "F8"]
        channels = []
        for i in range(self._n_channels):
            name = names[i] if i < len(names) else f"Ch{i+1}"
            channels.append(ChannelInfo(row_index=i, name=name, type="eeg", units="uV"))
        return SourceDescriptor(
            source_type=self.source_type,
            name=self.name,
            board_id=None,
            sampling_rate_hz=self._sr,
            channels=channels,
            num_rows=self._num_rows,
            timestamp_channel=self._timestamp_row,
            marker_channel=self._marker_row,
            package_num_channel=None,
            notes=(
                "NSC built-in simulated signal (deterministic sine+noise). "
                "NOT biological data. Fallback used only when BrainFlow is unavailable."
            ),
        )

    def supports_pause(self) -> bool:
        return True

    def supports_markers(self) -> bool:
        return True

    def start(self) -> None:
        with self._state_lock:
            if self._state in (AcquisitionState.RUNNING, AcquisitionState.STARTING):
                return
            self._state = AcquisitionState.STARTING
            self._last_error = None
        self._stop_event.clear()
        self._pause_event.clear()
        with self._record_lock:
            self._record_chunks = []
            self._record_samples = 0
        self._sample_index = 0
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, name="nsc-sim-poll", daemon=True)
        self._thread.start()
        self._set_state(AcquisitionState.RUNNING)

    def _generate_block(self, start_idx: int, n: int) -> np.ndarray:
        t = (np.arange(start_idx, start_idx + n, dtype=np.float64) / self._sr)
        out = np.zeros((self._num_rows, n), dtype=np.float64)
        # Channel-specific synthetic mixture: alpha (10 Hz), beta (20 Hz), theta (6 Hz), 50 Hz line noise, white noise.
        for ch in range(self._n_channels):
            phase = ch * 0.3
            alpha = (15.0 + 2 * ch) * np.sin(2 * np.pi * 10.0 * t + phase)
            beta = (5.0 + 0.5 * ch) * np.sin(2 * np.pi * 20.0 * t + phase / 2)
            theta = (8.0 + 0.3 * ch) * np.sin(2 * np.pi * 6.0 * t + phase / 3)
            line = 2.0 * np.sin(2 * np.pi * 50.0 * t)  # small line-noise component
            noise = self._rng.normal(0.0, 3.0, size=n)
            out[ch, :] = alpha + beta + theta + line + noise
        # timestamps: UNIX seconds
        out[self._timestamp_row, :] = (self._t0 or time.time()) + t
        # markers: 0.0 by default; pulse pending marker on first sample of block
        with self._marker_lock:
            marker = float(self._pending_marker)
            self._pending_marker = 0.0
        if marker != 0.0:
            out[self._marker_row, 0] = marker
        return out

    def _loop(self) -> None:
        next_tick = time.time()
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.02)
                next_tick = time.time()
                continue
            block = self._generate_block(self._sample_index, self._block_size)
            self._sample_index += self._block_size
            self._ring.append(block)
            with self._record_lock:
                self._record_chunks.append(block.copy())
                self._record_samples += block.shape[1]
            next_tick += self._block_size / self._sr
            sleep_for = next_tick - time.time()
            if sleep_for > 0:
                time.sleep(min(sleep_for, 0.2))
            else:
                # if we fell behind, reset schedule
                next_tick = time.time()

    def stop(self) -> None:
        with self._state_lock:
            if self._state in (AcquisitionState.STOPPED, AcquisitionState.IDLE, AcquisitionState.STOPPING):
                return
            self._state = AcquisitionState.STOPPING
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self._pause_event.clear()
        self._set_state(AcquisitionState.STOPPED)

    def pause(self) -> None:
        with self._state_lock:
            if self._state != AcquisitionState.RUNNING:
                raise RuntimeError("Can only pause when running")
            self._state = AcquisitionState.PAUSED
        self._pause_event.set()

    def resume(self) -> None:
        with self._state_lock:
            if self._state != AcquisitionState.PAUSED:
                raise RuntimeError("Can only resume when paused")
            self._pause_event.clear()
            self._state = AcquisitionState.RUNNING

    def get_latest(self, n_samples: int) -> np.ndarray:
        return self._ring.get_latest(n_samples)

    def get_all_recorded(self) -> np.ndarray:
        with self._record_lock:
            if not self._record_chunks:
                return np.zeros((self._num_rows, 0), dtype=np.float64)
            return np.concatenate(self._record_chunks, axis=1)

    def insert_marker(self, value: float) -> None:
        with self._marker_lock:
            self._pending_marker = float(value)

    def status(self):
        s = super().status()
        with self._record_lock:
            s["recorded_samples"] = self._record_samples
        s["ring_size"] = self._ring.size
        s["ring_capacity"] = self._ring.capacity
        s["total_written"] = self._ring.total_written
        return s
