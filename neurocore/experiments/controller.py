from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional
import time
import uuid
import numpy as np

from neurocore.simulator.engine import Simulator, NetworkConfig
from neurocore.observation_gateway.gateway import export_observation, observation_schema
from neurocore.decoder.base import Prediction


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class TrialRecord:
    trial_id: str
    experiment_id: str
    stimulus_label: str  # controller-only ground truth
    prediction: Optional[Dict[str, Any]]
    correct: Optional[bool]
    reward: Optional[float]
    observation_summary: Dict[str, Any]
    modality: str
    timestamp_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperimentController:
    """Orchestrates blind decoding experiments.

    Enforces separation:
    - Simulator produces TrialResult (contains stimulus label) internally.
    - Gateway exports observation WITHOUT label.
    - Decoder sees observation only and returns prediction.
    - Controller compares prediction to ground truth and emits feedback.
    """

    def __init__(self, config: NetworkConfig, modality: str = "extracellular_sim"):
        self.config = config
        self.modality = modality
        self.simulator = Simulator(config)
        self.experiment_id = _id("exp")
        self.records: List[TrialRecord] = []

    def run_trial(
        self,
        stimulus: str,
        decoder: Any,
        reward_correct: float = 1.0,
        reward_incorrect: float = -1.0,
        apply_feedback: bool = True,
        trial_seed: Optional[int] = None,
    ) -> TrialRecord:
        trial_id = _id("trial")
        # 1) Simulator generates internal result (has label)
        internal = self.simulator.run_trial(stimulus=stimulus, trial_id=trial_id, trial_seed=trial_seed)

        # 2) Gateway exports decoder-safe observation
        obs = export_observation(internal, modality=self.modality)

        # Safety assertion: observation must not contain label
        for k in ("stimulus", "stimulus_label", "label", "ground_truth", "word"):
            if k in obs:
                raise RuntimeError(f"Leakage detected: {k} in observation")

        # 3) Decoder predicts from observation only
        pred: Prediction = decoder.predict(obs)

        # 4) Controller evaluates
        correct = pred.predicted_label == stimulus
        reward = reward_correct if correct else reward_incorrect

        # 5) Feedback
        if apply_feedback and hasattr(decoder, "apply_feedback"):
            decoder.apply_feedback(correct_label=stimulus, reward=reward)

        record = TrialRecord(
            trial_id=trial_id,
            experiment_id=self.experiment_id,
            stimulus_label=stimulus,  # controller-only
            prediction=pred.to_dict(),
            correct=correct,
            reward=reward,
            observation_summary={
                "n_neurons": obs.get("n_neurons"),
                "duration_ms": obs.get("duration_ms"),
                "modality": obs.get("modality"),
                "n_spikes_total": int(np.sum(obs["spike_counts"])) if "spike_counts" in obs else None,
                "mean_population_rate_hz": float(np.mean(obs["population_rate_hz"])) if "population_rate_hz" in obs else None,
            },
            modality=self.modality,
            timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        self.records.append(record)
        return record

    def run_block(
        self,
        stimuli: List[str],
        decoder: Any,
        repeats: int = 1,
        shuffle: bool = True,
        seed: int = 0,
        reward_correct: float = 1.0,
        reward_incorrect: float = -1.0,
        apply_feedback: bool = True,
    ) -> List[TrialRecord]:
        rng = np.random.default_rng(seed)
        trials: List[str] = []
        for _ in range(repeats):
            block = list(stimuli)
            if shuffle:
                rng.shuffle(block)
            trials.extend(block)
        out = []
        for i, stim in enumerate(trials):
            out.append(self.run_trial(
                stimulus=stim,
                decoder=decoder,
                reward_correct=reward_correct,
                reward_incorrect=reward_incorrect,
                apply_feedback=apply_feedback,
                trial_seed=seed + i,
            ))
        return out

    def summary(self) -> Dict[str, Any]:
        total = len(self.records)
        correct = sum(1 for r in self.records if r.correct)
        by_label: Dict[str, Dict[str, int]] = {}
        for r in self.records:
            by_label.setdefault(r.stimulus_label, {"total": 0, "correct": 0})
            by_label[r.stimulus_label]["total"] += 1
            if r.correct:
                by_label[r.stimulus_label]["correct"] += 1
        return {
            "experiment_id": self.experiment_id,
            "modality": self.modality,
            "n_trials": total,
            "n_correct": correct,
            "accuracy": (correct / total) if total else None,
            "by_label": by_label,
        }
