import time

import numpy as np
import pytest

from nsc.acquisition import RingBuffer, SimulatedSignalSource


def test_ring_buffer_append_and_latest_order():
    rb = RingBuffer(n_rows=2, capacity=5)
    rb.append(np.array([[1, 2, 3], [10, 20, 30]], dtype=np.float64))
    out = rb.get_latest(2)
    assert out.shape == (2, 2)
    assert out[0].tolist() == [2.0, 3.0]
    assert out[1].tolist() == [20.0, 30.0]


def test_ring_buffer_wraparound():
    rb = RingBuffer(n_rows=1, capacity=4)
    rb.append(np.array([[1, 2, 3]], dtype=np.float64))
    rb.append(np.array([[4, 5, 6]], dtype=np.float64))
    out = rb.get_latest(4)
    assert out.shape == (1, 4)
    assert out[0].tolist() == [3.0, 4.0, 5.0, 6.0]
    assert rb.total_written == 6


def test_ring_buffer_rejects_wrong_shape():
    rb = RingBuffer(n_rows=2, capacity=4)
    with pytest.raises(ValueError):
        rb.append(np.array([1, 2, 3], dtype=np.float64))


def test_simulated_source_lifecycle_and_shapes():
    src = SimulatedSignalSource(sampling_rate_hz=100, n_channels=4, block_size=10)
    d = src.descriptor()
    assert d.sampling_rate_hz == 100
    assert d.num_rows == 6  # 4 channels + timestamp + marker
    assert d.timestamp_channel == 4
    assert d.marker_channel == 5

    src.start()
    time.sleep(0.35)
    latest = src.get_latest(20)
    assert latest.shape[0] == 6
    assert latest.shape[1] > 0
    # timestamps monotonic in latest window
    ts = latest[d.timestamp_channel]
    assert np.all(np.diff(ts) >= -1e-9)

    src.pause()
    paused_size = src.get_all_recorded().shape[1]
    time.sleep(0.15)
    paused_size2 = src.get_all_recorded().shape[1]
    assert paused_size2 == paused_size

    src.resume()
    time.sleep(0.2)
    src.insert_marker(1.0)
    time.sleep(0.1)
    src.stop()
    all_data = src.get_all_recorded()
    assert all_data.shape[0] == 6
    assert all_data.shape[1] > paused_size2
    assert src.state.value == "stopped"


def test_simulated_source_marker_recorded():
    src = SimulatedSignalSource(sampling_rate_hz=100, n_channels=2, block_size=10)
    src.start()
    time.sleep(0.2)
    src.insert_marker(42.0)
    time.sleep(0.2)
    src.stop()
    data = src.get_all_recorded()
    marker_row = src.descriptor().marker_channel
    assert marker_row is not None
    assert np.any(data[marker_row] == 42.0)


def test_brainflow_synthetic_source_if_available():
    brainflow = pytest.importorskip("brainflow")
    from nsc.acquisition import BrainFlowSyntheticSource

    src = BrainFlowSyntheticSource()
    d = src.descriptor()
    assert d.source_type == "synthetic_brainflow"
    assert d.sampling_rate_hz == 250
    assert d.num_rows == 32
    assert len([c for c in d.channels if c.type == "eeg"]) == 16

    src.start()
    time.sleep(2.0)
    latest = src.get_latest(100)
    src.stop()
    all_data = src.get_all_recorded()
    assert latest.shape == (32, 100)
    assert all_data.shape[0] == 32
    assert all_data.shape[1] > 200
    # timestamp channel monotonic
    ts = all_data[d.timestamp_channel]
    assert np.all(np.diff(ts) >= -1e-6)
