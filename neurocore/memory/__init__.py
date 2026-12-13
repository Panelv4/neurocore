"""Memory experiment modules (computational, simulator-based).

These modules study memory as neural activity + synaptic change + retrieval dynamics.
They do NOT store text labels in an external memory store as the memory mechanism.
"""
from .associative import AssociativeMemoryExperiment, AssociativeMemoryConfig
from .pairing import run_pairing_experiment, PairingConfig

__all__ = ["AssociativeMemoryExperiment", "AssociativeMemoryConfig", "run_pairing_experiment", "PairingConfig"]
