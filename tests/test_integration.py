"""Integration layer tests with a fake GUI and a fake microphone (no display or sound card)."""
import csv
import threading

import numpy as np
import pytest

import app.integration as integration
from app.integration import RecognitionResult, VoiceController
from app.microphone import MicrophoneError


class FakeApp:
    """Records every display call. post() runs immediately, like the Tk queue would."""
    def __init__(self, expected=None):
        self.calls, self.done, self.expected_command = [], threading.Event(), expected

    def __getattr__(self, name):
        if name.startswith(("set_", "show_", "enable_")):
            def record(*args, **kwargs):
                self.calls.append((name, args))
                if name in ("show_message", "show_error") and args and "ready" not in args[0]:
                    self.done.set()
            return record
        raise AttributeError(name)

    def post(self, fn, *args):
        fn(*args)

    def last(self, name):
        return [a for n, a in self.calls if n == name][-1]

    def wait(self):
        assert self.done.wait(5)
        self.done.clear()


class FakeMic:
    def __init__(self, seconds=1.0, fail=False):
        self.seconds, self.fail, self.recording = seconds, fail, False

    def start(self):
        if self.fail:
            raise MicrophoneError("no microphone")
        self.recording = True

    def stop(self):
        self.recording = False
        return np.zeros(int(16000 * self.seconds), np.float32), 16000


@pytest.fixture
def fake_models(monkeypatch):
    seen = []
    monkeypatch.setattr(integration, "load_recognizer", lambda name: None)
    monkeypatch.setattr(integration, "_activate", lambda name: None)
    def fake_recognize(name, audio, sr=None):
        seen.append(name)
        if name == "Broken (custom)":
            raise RuntimeError("model crashed")
        cmd = "NEXT" if name == "Whisper (pretrained)" else None
        return RecognitionResult(name, "التالي" if cmd else "", cmd, 0.9 if cmd else 0.2, 12.0,
                                 {"NEXT": 0.9, "UNKNOWN": 0.1} if cmd else {"UNKNOWN": 0.8, "PLAY": 0.2})
    monkeypatch.setattr(integration, "recognize", fake_recognize)
    return seen


def _controller(app, mic, tmp_path, models=("Whisper (pretrained)", "CNN (custom)")):
    c = VoiceController(app, recognizers=list(models), microphone=mic, log_dir=tmp_path)
    app.calls.clear()
    return c


def _log(tmp_path):
    with open(tmp_path / "realtime_log.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_microphone_recognition_is_shown_saved_and_logged(fake_models, tmp_path):
    app = FakeApp(expected="NEXT")
    c = _controller(app, FakeMic(), tmp_path)
    c.start_recording()
    assert app.last("set_recording") == (True,)
    c.stop_recording()
    app.wait()
    result, response_ms, expected = app.last("show_result")
    assert result.command == "NEXT" and result.text == "التالي" and response_ms >= 0 and expected == "NEXT"
    row = _log(tmp_path)[0]
    assert row["source"] == "microphone" and row["correct"] == "1" and row["transcription"] == "التالي"
    assert row["audio_file"].endswith(".wav") and len(list(tmp_path.glob("rec_*.wav"))) == 1


def test_not_understood_is_logged_as_unknown(fake_models, tmp_path):
    app = FakeApp(expected="PLAY")
    c = _controller(app, FakeMic(), tmp_path)
    c.model = "CNN (custom)"
    c.process_file("clip.wav")
    app.wait()
    assert "No command" in app.last("show_message")[0]
    row = _log(tmp_path)[0]
    assert row["command"] == "UNKNOWN" and row["correct"] == "0" and row["source"] == "file"
    assert row["scores"] == "UNKNOWN:0.800 PLAY:0.200"


def test_compare_runs_every_model_on_the_last_audio(fake_models, tmp_path):
    app = FakeApp()
    c = _controller(app, FakeMic(), tmp_path)
    c.process_file("clip.wav")
    app.wait()
    fake_models.clear()
    c.compare_all()
    app.wait()
    assert fake_models == ["Whisper (pretrained)", "CNN (custom)"]
    assert len(_log(tmp_path)) == 3 and _log(tmp_path)[-1]["correct"] == ""


def test_too_short_recording_is_rejected(fake_models, tmp_path):
    app = FakeApp()
    c = _controller(app, FakeMic(seconds=0.1), tmp_path)
    c.start_recording(); c.stop_recording()
    assert "too short" in app.last("show_message")[0]
    assert not (tmp_path / "realtime_log.csv").exists()


def test_missing_microphone_shows_error(fake_models, tmp_path):
    app = FakeApp()
    c = _controller(app, FakeMic(fail=True), tmp_path)
    c.start_recording()
    assert "no microphone" in app.last("show_error")[0]
    assert not [a for n, a in app.calls if n == "set_recording" and a == (True,)]


def test_model_error_is_shown_not_raised(fake_models, tmp_path):
    app = FakeApp()
    c = _controller(app, FakeMic(), tmp_path, models=("Broken (custom)",))
    c.process_file("clip.wav")
    app.wait()
    assert "model crashed" in app.last("show_error")[0]
    assert app.last("set_processing") == (False,)


def test_no_models_available(tmp_path):
    app = FakeApp()
    VoiceController(app, recognizers=[], microphone=FakeMic(), log_dir=tmp_path)
    assert "No recognition models" in app.last("show_error")[0]


def test_preload_loads_every_model_once(fake_models, tmp_path):
    app = FakeApp()
    names = ["LSTM (custom)", "Wav2Vec 2.0 (pretrained)", "Whisper (pretrained)"]
    VoiceController(app, recognizers=names, microphone=FakeMic(), preload=True, log_dir=tmp_path)
    app.wait()
    assert fake_models == names and "All 3 models loaded" in app.last("show_message")[0]
    assert app.last("set_processing") == (False,)
