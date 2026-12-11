from .base import AcquisitionState, ChannelInfo, RingBuffer, SignalSource, SourceDescriptor
from .synthetic_source import SimulatedSignalSource

try:
    from .brainflow_source import BrainFlowSyntheticSource
except Exception:  # pragma: no cover
    BrainFlowSyntheticSource = None  # type: ignore

__all__ = [
    "AcquisitionState",
    "ChannelInfo",
    "RingBuffer",
    "SignalSource",
    "SourceDescriptor",
    "SimulatedSignalSource",
    "BrainFlowSyntheticSource",
]
