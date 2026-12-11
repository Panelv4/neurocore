from __future__ import annotations

import threading
import time
from typing import List, Optional

import numpy as np

from .base import AcquisitionState, ChannelInfo, RingBuffer, SignalSource, SourceDescriptor


class BrainFlowSyntheticSource(SignalSource):
    """BrainFlow Synthetic Board source.

    Uses BrainFlow's Synthetic Board (BoardIds.SYNTHETIC_BOARD). The board
    generates synthetic data and requires no hardware. This is a software test
    source; it does NOT produce biological measurements.

    Raw samples are drained from BrainFlow's ring buffer into an in-memory
    recording buffer so they are preserved for the session.
    """

    source_type = "synthetic_brainflow"
    name = "BrainFlow Synthetic Board"

    def __init__(self, ring_capacity: int = 2500, poll_interval_s: float = 0.05):
        super().__init__()
        self._ring_capacity = int(ring_capacity)
        self._poll_interval_s = float(poll_interval_s)
        self._board = None
        self._board_id: Optional[int] = None
        self._descriptor: Optional[SourceDescriptor] = None
        self._ring: Optional[RingBuffer] = None
        self._record_chunks: List[np.ndarray] = []
        self._record_rows: int = 0
        self._record_samples: int = 0
        self._record_lock = threading.Lock()
        self._poll_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # when set, acquisition is paused
        self._marker_lock = threading.Lock()

    def _import_brainflow(self):
        try:
            from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
        except Exception as e:  # pragma: no cover - depends on env
            raise RuntimeError(
                "BrainFlow Python package is not available. Install with `pip install brainflow`."
            ) from e
        return BoardIds, BoardShim, BrainFlowInputParams

    def _build_descriptor(self, BoardShim, BoardIds) -> SourceDescriptor:
        board_id = int(BoardIds.SYNTHETIC_BOARD.value)
        desc = BoardShim.get_board_descr(board_id)
        sr = int(BoardShim.get_sampling_rate(board_id))
        eeg_channels = list(BoardShim.get_eeg_channels(board_id))
        eeg_names = list(BoardShim.get_eeg_names(board_id))
        timestamp_channel = int(BoardShim.get_timestamp_channel(board_id))
        try:
            marker_channel = int(BoardShim.get_marker_channel(board_id))
        except Exception:
            marker_channel = None
        try:
            pkg_channel = int(BoardShim.get_package_num_channel(board_id))
        except Exception:
            pkg_channel = None
        num_rows = int(desc.get("num_rows", BoardShim.get_num_rows(board_id)))

        # Map names to eeg channels in order.
        channels: List[ChannelInfo] = []
        for i, ch_row in enumerate(eeg_channels):
            name = eeg_names[i] if i < len(eeg_names) else f"EEG_{i+1}"
            channels.append(ChannelInfo(row_index=int(ch_row), name=name, type="eeg", units="uV"))

        # Also expose accel/gyro as optional metadata? For v0.1 we keep EEG as primary
        # but retain full rows in raw recordings. We include non-EEG channels as info.
        accel = [int(x) for x in desc.get("accel_channels", [])]
        gyro = [int(x) for x in desc.get("gyro_channels", [])]
        other = [int(x) for x in desc.get("other_channels", [])]
        for i, row in enumerate(accel):
            channels.append(ChannelInfo(row_index=row, name=f"Accel_{i+1}", type="accel", units="g"))
        for i, row in enumerate(gyro):
            channels.append(ChannelInfo(row_index=row, name=f"Gyro_{i+1}", type="gyro", units="deg/s"))
        for i, row in enumerate(other):
            channels.append(ChannelInfo(row_index=row, name=f"Other_{i+1}", type="other", units="unknown"))

        return SourceDescriptor(
            source_type=self.source_type,
            name=self.name,
            board_id=board_id,
            sampling_rate_hz=sr,
            channels=channels,
            num_rows=num_rows,
            timestamp_channel=timestamp_channel,
            marker_channel=marker_channel,
            package_num_channel=pkg_channel,
            notes=(
                "BrainFlow Synthetic Board (software-generated). Not biological data. "
                "Requires no hardware."
            ),
        )

    def descriptor(self) -> SourceDescriptor:
        if self._descriptor is None:
            BoardIds, BoardShim, _ = self._import_brainflow()
            self._descriptor = self._build_descriptor(BoardShim, BoardIds)
        return self._descriptor

    def supports_pause(self) -> bool:
        return True

    def supports_markers(self) -> bool:
        d = self.descriptor()
        return d.marker_channel is not None

    def start(self) -> None:
        with self._state_lock:
            if self._state in (AcquisitionState.RUNNING, AcquisitionState.STARTING):
                return
            self._state = AcquisitionState.STARTING
            self._last_error = None
        try:
            BoardIds, BoardShim, BrainFlowInputParams = self._import_brainflow()
            desc = self._build_descriptor(BoardShim, BoardIds)
            params = BrainFlowInputParams()
            board = BoardShim(desc.board_id, params)
            board.prepare_session()
            board.start_stream(450000)
            self._board = board
            self._board_id = desc.board_id
            self._descriptor = desc
            self._ring = RingBuffer(desc.num_rows, self._ring_capacity)
            with self._record_lock:
                self._record_chunks = []
                self._record_rows = desc.num_rows
                self._record_samples = 0
            self._stop_event.clear()
            self._pause_event.clear()
            self._poll_thread = threading.Thread(target=self._poll_loop, name="nsc-brainflow-poll", daemon=True)
            self._poll_thread.start()
            self._set_state(AcquisitionState.RUNNING)
        except Exception as e:
            self._board = None
            self._set_error(f"Failed to start BrainFlow Synthetic Board: {e}")
            raise

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if self._pause_event.is_set():
                    time.sleep(self._poll_interval_s)
                    continue
                board = self._board
                ring = self._ring
                if board is None or ring is None:
                    time.sleep(self._poll_interval_s)
                    continue
                # get_board_data() drains BrainFlow's buffer (preserves all samples by moving them to our store)
                data = board.get_board_data()
                if data is not None and isinstance(data, np.ndarray) and data.size > 0:
                    if data.ndim == 2 and data.shape[0] == ring.n_rows and data.shape[1] > 0:
                        ring.append(data)
                        with self._record_lock:
                            self._record_chunks.append(np.array(data, copy=True))
                            self._record_samples += int(data.shape[1])
            except Exception as e:
                self._set_error(f"Acquisition polling error: {e}")
                return
            time.sleep(self._poll_interval_s)

    def stop(self) -> None:
        with self._state_lock:
            if self._state in (AcquisitionState.STOPPED, AcquisitionState.IDLE, AcquisitionState.STOPPING):
                return
            self._state = AcquisitionState.STOPPING
        self._stop_event.set()
        try:
            if self._poll_thread and self._poll_thread.is_alive():
                self._poll_thread.join(timeout=2.0)
        except Exception:
            pass
        try:
            board = self._board
            if board is not None:
                try:
                    # Drain any remaining samples before stopping.
                    data = board.get_board_data()
                    if data is not None and isinstance(data, np.ndarray) and data.size > 0:
                        if self._ring is not None and data.ndim == 2 and data.shape[0] == self._ring.n_rows:
                            self._ring.append(data)
                            with self._record_lock:
                                self._record_chunks.append(np.array(data, copy=True))
                                self._record_samples += int(data.shape[1])
                except Exception:
                    pass
                try:
                    board.stop_stream()
                except Exception:
                    pass
                try:
                    board.release_session()
                except Exception:
                    pass
        finally:
            self._board = None
            self._poll_thread = None
            self._pause_event.clear()
            self._set_state(AcquisitionState.STOPPED)

    def pause(self) -> None:
        with self._state_lock:
            if self._state != AcquisitionState.RUNNING:
                raise RuntimeError("Can only pause when running")
            self._state = AcquisitionState.PAUSED
        # Pause at NSC level: stop draining into recording, but keep BrainFlow stream alive
        # to avoid board-specific stop/start issues. The ring buffer will not advance.
        # We also stop the BrainFlow stream to avoid unbounded internal buffer growth.
        board = self._board
        if board is not None:
            try:
                # Drain pending data before pausing.
                data = board.get_board_data()
                if data is not None and isinstance(data, np.ndarray) and data.size > 0 and self._ring is not None:
                    if data.ndim == 2 and data.shape[0] == self._ring.n_rows:
                        self._ring.append(data)
                        with self._record_lock:
                            self._record_chunks.append(np.array(data, copy=True))
                            self._record_samples += int(data.shape[1])
            except Exception:
                pass
            try:
                board.stop_stream()
            except Exception:
                pass
        self._pause_event.set()

    def resume(self) -> None:
        with self._state_lock:
            if self._state != AcquisitionState.PAUSED:
                raise RuntimeError("Can only resume when paused")
            self._state = AcquisitionState.STARTING
        board = self._board
        if board is None:
            self._set_error("Cannot resume: board session is not active")
            raise RuntimeError("Cannot resume: board session is not active")
        try:
            board.start_stream(450000)
            self._pause_event.clear()
            self._set_state(AcquisitionState.RUNNING)
        except Exception as e:
            self._set_error(f"Failed to resume: {e}")
            raise

    def get_latest(self, n_samples: int) -> np.ndarray:
        if self._ring is None:
            d = self.descriptor()
            return np.zeros((d.num_rows, 0), dtype=np.float64)
        return self._ring.get_latest(n_samples)

    def get_all_recorded(self) -> np.ndarray:
        with self._record_lock:
            if not self._record_chunks:
                return np.zeros((self._record_rows or 0, 0), dtype=np.float64)
            return np.concatenate(self._record_chunks, axis=1)

    def insert_marker(self, value: float) -> None:
        board = self._board
        if board is None:
            raise RuntimeError("No active BrainFlow session")
        with self._marker_lock:
            board.insert_marker(float(value))

    def status(self):
        s = super().status()
        with self._record_lock:
            s["recorded_samples"] = self._record_samples
        if self._ring is not None:
            s["ring_size"] = self._ring.size
            s["ring_capacity"] = self._ring.capacity
            s["total_written"] = self._ring.total_written
        return s
