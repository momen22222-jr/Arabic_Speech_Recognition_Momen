 """Shared pieces for the pretrained ASR wrappers: audio input, device choice, result type."""
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np

from src.preprocessing.audio_preprocessing import TARGET_SAMPLE_RATE, load_and_preprocess_audio

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".opus"}


class UnsupportedAudioError(ValueError):
    """Raised when audio input cannot be read or is in an unsupported format."""


class ModelLoadError(RuntimeError):
    """Raised when a checkpoint cannot be loaded or is not a usable Arabic ASR model."""


@dataclass
class Transcription:
    text: str
    model: str
    checkpoint: str
    inference_time_ms: float
    audio_duration_s: float


def prepare_audio(audio, sample_rate: int | None = None) -> np.ndarray:
    """Return mono float32 16 kHz peak-normalized audio, using Momen's preprocessing.

    audio: a file path, or a numpy array (then sample_rate is required, e.g. from a microphone).
    """
    if isinstance(audio, (str, Path)):
        path = Path(audio)
        if not path.exists():
            raise UnsupportedAudioError(f"Audio file does not exist: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise UnsupportedAudioError(
                f"Unsupported audio format '{path.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
        source = str(path)
    elif isinstance(audio, np.ndarray):
        if sample_rate is None:
            raise UnsupportedAudioError("sample_rate is required when passing a numpy array.")
        source = {"array": audio, "sampling_rate": sample_rate}
    else:
        raise UnsupportedAudioError(f"Unsupported audio input type: {type(audio).__name__}")
    try:
        waveform, _, _ = load_and_preprocess_audio(source, target_sr=TARGET_SAMPLE_RATE)
    except Exception as e:  # librosa/soundfile raise many different types
        raise UnsupportedAudioError(f"Could not read audio: {e}") from e
    return waveform


def pick_device(device: str | None = None) -> str:
    import torch
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class Stopwatch:
    """Wall-clock timer that waits for queued GPU work, so timings are real."""

    def __init__(self, device: str):
        self.device = device

    def _sync(self):
        if self.device.startswith("cuda"):
            import torch
            torch.cuda.synchronize()

    def __enter__(self):
        self._sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._sync()
        self.ms = (time.perf_counter() - self.start) * 1000
