"""Connects speech recognition to the GUI (part E).

Recognisers (all return a RecognitionResult):
    pretrained ASR  (Abdelaziz): audio -> Arabic text -> command_detector -> command
    custom models   (Moaz):      audio -> command class directly (no transcription)
Audio goes through Momen's preprocessing (mono, 16 kHz, normalised) inside each model.

Flow: mic button -> MicrophoneRecorder -> stop -> background thread recognises -> result posted
to the Tk thread. Response time runs from "stop recording" (or file chosen) to the result shown.
Custom models write no text, so every result also carries `scores`: the probability of each of the
7 classes (custom) or how well the transcription matches each command (pretrained). The GUI shows
them, and "Play back" replays the audio, so a listener can check what was said against the result.
Every recognition is logged for real-time testing: microphone audio to outputs/realtime/*.wav and
one row per result to outputs/realtime/realtime_log.csv (with the expected command, if chosen).
"""
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import threading
import time

import numpy as np
import soundfile as sf

from app.command_detector import detect_command
from app.microphone import MicrophoneError, MicrophoneRecorder

# Both listed best-first (docs/final_evaluation_report.md); the first available one is the default.
PRETRAINED = {"Wav2Vec 2.0 (pretrained)": "wav2vec2", "XLS-R (pretrained)": "xlsr",
              "Whisper (pretrained)": "whisper", "HuBERT (pretrained)": "hubert"}
CUSTOM = {"LSTM (custom)": "lstm", "CNN (custom)": "cnn", "SVM (custom)": "svm", "HMM (custom)": "hmm"}
MIN_SECONDS = 0.3
LOG_DIR = Path(__file__).resolve().parents[1] / "outputs" / "realtime"
LOG_FIELDS = ["timestamp", "source", "audio_file", "model", "transcription", "command", "confidence",
              "inference_ms", "response_ms", "expected", "correct", "scores"]


@dataclass
class RecognitionResult:
    model: str
    text: str                  # transcription ("" for custom classifiers)
    command: str | None        # PLAY, PAUSE, ... or None when not understood
    confidence: float | None
    inference_time_ms: float
    scores: dict | None = None  # label -> probability (custom) or text-match score (pretrained)


def _activate(display_name):
    """Keep the chosen pretrained model on the GPU and park the other loaded ones in RAM
    (all of them when a custom model is chosen). Custom models are tiny and stay put."""
    from src.models.pretrained_models import activate
    activate(PRETRAINED.get(display_name))


def available_recognizers() -> list[str]:
    """Display names of every recogniser that can run on this machine (custom first: faster, and
    more accurate on the command test set)."""
    from src.custom_models.custom_models import available_custom_models
    trained = set(available_custom_models())
    names = [n for n, key in CUSTOM.items() if key in trained]
    try:
        import torch, transformers  # noqa: F401
        names += list(PRETRAINED)
    except ImportError:
        pass
    return names


def load_recognizer(display_name: str):
    """Load (cached) model behind a display name. Slow on first call for pretrained models."""
    if display_name in PRETRAINED:
        from src.models.pretrained_models import load_model
        return load_model(PRETRAINED[display_name])
    from src.custom_models.custom_models import load_custom_model
    return load_custom_model(CUSTOM[display_name])


def recognize(display_name: str, audio, sample_rate=None) -> RecognitionResult:
    model = load_recognizer(display_name)
    if display_name in PRETRAINED:
        t = model.transcribe(audio, sample_rate)
        d = detect_command(t.text)
        return RecognitionResult(display_name, t.text, d.command, d.confidence, t.inference_time_ms, d.scores)
    p = model.predict_audio(audio, sample_rate)
    return RecognitionResult(display_name, "", p.command, p.confidence, p.inference_time_ms, p.scores)


class VoiceController:
    """Plugs recording + recognition into the SpeechApp through its hooks."""

    def __init__(self, app, recognizers=None, microphone=None, preload=False, log_dir=LOG_DIR):
        self.app, self.log_dir, self.last_audio = app, Path(log_dir), None
        self.mic = microphone or MicrophoneRecorder(on_auto_stop=lambda: app.post(self.stop_recording))
        self.names = recognizers if recognizers is not None else available_recognizers()
        self.model = self.names[0] if self.names else None
        app.set_models(self.names, selected=self.model)
        app.on_start_recording = self.start_recording
        app.on_stop_recording = self.stop_recording
        app.on_upload_audio = self.process_file
        app.on_model_changed = self.change_model
        app.on_compare = self.compare_all
        app.on_play = self.play_last
        if not self.names:
            app.show_error("No recognition models available. Install requirements-models.txt "
                           "or train the custom models.")
        elif preload:
            self._preload_all()
        else:
            self.change_model(self.model)

    # --- hooks (called on the Tk thread) ---------------------------------
    def change_model(self, name):
        """Load the model if needed and put it on the GPU; loaded pretrained models wait in RAM."""
        self.model = name
        self.app.set_processing(True, f"Loading {name}…")
        self._in_background(lambda: (load_recognizer(name), _activate(name)),
                            lambda _: (self.app.set_processing(False),
                                       self.app.show_message(f"{name} ready. Press the microphone and speak.",
                                                             "success")))

    def _preload_all(self):
        """Load and warm up every model once at startup, so switching during a demo is immediate."""
        names = self.names
        def work():
            noise = np.random.default_rng(0).normal(0, 0.01, 16_000).astype(np.float32)
            for i, name in enumerate(names, 1):
                self.app.post(self.app.set_processing, True, f"Preloading {i}/{len(names)}: {name}…")
                recognize(name, noise, 16_000)  # loads it; the first run also sets up the GPU kernels
                _activate(self.model)           # park pretrained models in RAM, keep the selected one on GPU
        self.app.set_processing(True, "Preloading models…")
        self._in_background(work, lambda _: (self.app.set_processing(False), self.app.show_message(
            f"All {len(names)} models loaded: switching is immediate.", "success")))

    def start_recording(self):
        try:
            self.mic.start()
        except MicrophoneError as e:
            self.app.show_error(str(e))
            return
        self.app.set_recording(True)

    def stop_recording(self):
        if not self.mic.recording:
            return
        audio, sr = self.mic.stop()
        self.app.set_recording(False)
        if len(audio) < MIN_SECONDS * sr:
            self.app.show_message("Recording too short. Hold the button a little longer.", "warning")
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"rec_{datetime.now():%Y%m%d_%H%M%S}.wav"
        sf.write(path, audio, sr)
        self._recognize(str(path), "microphone")

    def process_file(self, path):
        self._recognize(path, "file")

    def compare_all(self):
        """Run every model on the last audio, one after another, each shown and logged."""
        if not self.last_audio:
            return
        path, source = self.last_audio
        names, selected, expected = list(self.names), self.model, self.app.expected_command
        def work():
            out = []
            for i, name in enumerate(names, 1):
                self.app.post(self.app.set_processing, True, f"Model {i}/{len(names)}: {name}…")
                started = time.perf_counter()
                load_recognizer(name); _activate(name)
                r = recognize(name, path)
                out.append((r, (time.perf_counter() - started) * 1000))
            _activate(selected)
            return out
        def done(results):
            self.app.set_processing(False)
            for r, ms in results:
                self._show(r, ms, path, source, expected)
            self.app.show_message(f"Ran all {len(results)} models on the same audio (see history).", "success")
        self.app.set_processing(True, "Running all models…")
        self._in_background(work, done)

    def play_last(self):
        """Replay the last audio so everyone hears what the models were given."""
        if not self.last_audio:
            return
        try:
            import sounddevice as sd
            audio, sr = sf.read(self.last_audio[0], dtype="float32")
            sd.stop()
            sd.play(audio, sr)
        except Exception as e:  # no output device, unreadable file
            self.app.show_error(f"Cannot play the audio: {e}")

    # --- recognition -------------------------------------------------------
    def _recognize(self, path, source):
        if not self.model:
            self.app.show_error("No model selected.")
            return
        self.last_audio = (path, source)
        started, name, expected = time.perf_counter(), self.model, self.app.expected_command
        self.app.set_processing(True, "Recognising…")
        self._in_background(lambda: recognize(name, path),
                            lambda r: (self.app.set_processing(False),
                                       self._show(r, (time.perf_counter() - started) * 1000, path, source, expected),
                                       self.app.enable_compare()))

    def _show(self, r: RecognitionResult, response_ms, path, source, expected):
        self._log(r, response_ms, path, source, expected)
        self.app.show_result(r, response_ms, expected)
        if r.command:
            self.app.show_message(f"Detected command: {r.command}", "success")
        else:
            self.app.show_message("No command recognised. Try again, or check the transcription.", "warning")

    def _log(self, r, response_ms, path, source, expected):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = self.log_dir / "realtime_log.csv"
        new = not log.exists()
        with open(log, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"timestamp": datetime.now().isoformat(timespec="seconds"), "source": source,
                        "audio_file": path, "model": r.model, "transcription": r.text,
                        "command": r.command or "UNKNOWN", "confidence": round(r.confidence or 0, 4),
                        "inference_ms": round(r.inference_time_ms, 1), "response_ms": round(response_ms, 1),
                        "expected": expected or "",
                        "correct": "" if expected is None else int((r.command or "UNKNOWN") == expected),
                        "scores": " ".join(f"{k}:{v:.3f}" for k, v in sorted(
                            (r.scores or {}).items(), key=lambda kv: -kv[1]))})

    def _in_background(self, work, done):
        def run():
            try:
                result = work()
            except Exception as e:  # model load/inference errors -> message, never a crash
                self.app.post(self.app.set_processing, False)
                self.app.post(self.app.show_error, f"{type(e).__name__}: {e}")
                return
            self.app.post(done, result)
        threading.Thread(target=run, daemon=True).start()
