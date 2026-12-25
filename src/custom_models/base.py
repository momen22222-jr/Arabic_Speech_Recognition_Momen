"""Common interface of the four custom command classifiers.

Every classifier: fit(X_train, y_train, X_val, y_val) -> self, predict_proba(X) -> (n, classes),
save(path), load(path), and a `feature` name from feature_extraction.FEATURE_FUNCS.
"""
from dataclasses import dataclass
import time

import numpy as np

from src.custom_models.feature_extraction import FEATURE_FUNCS, load_clip

UNKNOWN = "UNKNOWN"
LABELS = ["PLAY", "PAUSE", "NEXT", "PREVIOUS", "VOLUME_UP", "VOLUME_DOWN", UNKNOWN]
MIN_CONFIDENCE = 0.6


@dataclass
class CommandPrediction:
    command: str | None          # None when UNKNOWN or not confident enough
    label: str                   # raw top label, including UNKNOWN
    confidence: float
    model: str
    inference_time_ms: float
    scores: dict | None = None   # probability of every label in LABELS (sums to 1)


class CommandClassifier:
    name = "base"
    feature = "stats"

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError

    def predict_audio(self, audio, sample_rate=None, min_confidence=MIN_CONFIDENCE) -> CommandPrediction:
        """Classify one recording (file path or numpy array). Timing covers features + model."""
        wave = load_clip(audio, sample_rate)
        t0 = time.perf_counter()
        x = FEATURE_FUNCS[self.feature](wave)
        probs = self.predict_proba([x])[0]
        ms = (time.perf_counter() - t0) * 1000
        top = int(np.argmax(probs))
        label, conf = LABELS[top], float(probs[top])
        command = label if label != UNKNOWN and conf >= min_confidence else None
        return CommandPrediction(command, label, conf, self.name, ms, dict(zip(LABELS, map(float, probs))))
