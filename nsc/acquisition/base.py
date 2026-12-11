from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Dict, List, Optional

import numpy as np


class AcquisitionState(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass(frozen=True)
class ChannelInfo:
    row_index: int
    name: str
    type: str = "eeg"  # eeg/emg/ecg/eog/accel/gyro/other
    units: str = "uV"


@dataclass
class SourceDescriptor:
    source_type: str  # e.g. synthetic_brainflow, synthetic_nsc
    name: str
    board_id: Optional[int] = None
    sampling_rate_hz: int = 250
    channels: List[ChannelInfo] = field(default_factory=list)
    num_rows: int = 0
    timestamp_channel: Optional[int] = None
    marker_channel: Optional[int] = None
    package_num_channel: Optional[int] = None
    notes: str = ""


class RingBuffer:
    """Fixed-capacity ring buffer for (n_rows, n_samples) float64 data.

    Stores the most recent `capacity` samples. Thread-safe for single-producer/
    single-consumer usage via a lock (good enough for NSC 0.1).
    """

    def __init__(self, n_rows: int, capacity: int):
        if n_rows <= 0 or capacity <= 0:
            raise ValueError("n_rows and capacity must be positive")
        self.n_rows = int(n_rows)
        self.capacity = int(capacity)
        self._buf = np.zeros((self.n_rows, self.capacity), dtype=np.float64)
        self._write_pos = 0
        self._size = 0
        self._total_written = 0
        self._lock = threading.Lock()

    @property
    def size(self) -> int:
        with self._lock:
            return self._size

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total_written

    def append(self, data: np.ndarray) -> None:
        """Append data with shape (n_rows, n_samples)."""
        if data.ndim != 2 or data.shape[0] != self.n_rows:
            raise ValueError(
                f"expected shape ({self.n_rows}, n_samples), got {data.shape}"
            )
        n = int(data.shape[1])
        if n == 0:
            return
        with self._lock:
            if n >= self.capacity:
                # Keep only the last capacity samples.
                self._buf[:, :] = data[:, -self.capacity :]
                self._write_pos = 0
                self._size = self.capacity
                self._total_written += n
                return
            end_space = self.capacity - self._write_pos
            if n <= end_space:
                self._buf[:, self._write_pos : self._write_pos + n] = data
            else:
                first = end_space
                second = n - first
                self._buf[:, self._write_pos :] = data[:, :first]
                self._buf[:, :second] = data[:, first:]
            self._write_pos = (self._write_pos + n) % self.capacity
            self._size = min(self.capacity, self._size + n)
            self._total_written += n

    def get_latest(self, n_samples: int) -> np.ndarray:
        """Return the latest up to n_samples as (n_rows, m) in chronological order."""
        with self._lock:
            if self._size == 0:
                return np.zeros((self.n_rows, 0), dtype=np.float64)
            m = min(int(n_samples), self._size)
            start = (self._write_pos - m) % self.capacity
            if start + m <= self.capacity:
                return self._buf[:, start : start + m].copy()
            first = self.capacity - start
            second = m - first
            return np.concatenate(
                (self._buf[:, start:].copy(), self._buf[:, :second].copy()), axis=1
            )

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0)
            self._write_pos = 0
            self._size = 0
            self._total_written = 0


class SignalSource:
    """Abstract acquisition source.

    Implementations must preserve raw samples and expose timestamps.
    """

    source_type: str = "unknown"
    name: str = "unknown"

    def __init__(self) -> None:
        self._state = AcquisitionState.IDLE
        self._state_lock = threading.Lock()
        self._last_error: Optional[str] = None
        self._created_at = time.time()

    @property
    def state(self) -> AcquisitionState:
        with self._state_lock:
            return self._state

    def _set_state(self, state: AcquisitionState) -> None:
        with self._state_lock:
            self._state = state

    @property
    def last_error(self) -> Optional[str]:
        with self._state_lock:
            return self._last_error

    def _set_error(self, message: str) -> None:
        with self._state_lock:
            self._last_error = message
            self._state = AcquisitionState.ERROR

    def descriptor(self) -> SourceDescriptor:
        raise NotImplementedError

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def pause(self) -> None:
        raise NotImplementedError("Pause not supported by this source")

    def resume(self) -> None:
        raise NotImplementedError("Resume not supported by this source")

    def get_latest(self, n_samples: int) -> np.ndarray:
        """Return latest samples as (n_rows, m) in chronological order."""
        raise NotImplementedError

    def get_all_recorded(self) -> np.ndarray:
        """Return all raw samples recorded during the current session."""
        raise NotImplementedError

    def insert_marker(self, value: float) -> None:
        raise NotImplementedError("Markers not supported by this source")

    def supports_pause(self) -> bool:
        return False

    def supports_markers(self) -> bool:
        return False

    def status(self) -> Dict[str, object]:
        d = self.descriptor()
        return {
            "source_type": d.source_type,
            "name": d.name,
            "board_id": d.board_id,
            "sampling_rate_hz": d.sampling_rate_hz,
            "num_rows": d.num_rows,
            "num_channels": len(d.channels),
            "channel_names": [c.name for c in d.channels],
            "channel_types": [c.type for c in d.channels],
            "timestamp_channel": d.timestamp_channel,
            "marker_channel": d.marker_channel,
            "state": self.state.value,
            "last_error": self.last_error,
            "supports_pause": self.supports_pause(),
            "supports_markers": self.supports_markers(),
            "notes": d.notes,
        }
