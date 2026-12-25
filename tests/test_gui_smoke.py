"""Smoke test for the speech recognition window. Skipped when no display is available."""
import threading
import time

import pytest

pytest.importorskip("customtkinter")

from app.integration import RecognitionResult  # noqa: E402


@pytest.fixture(scope="module")
def app():
    import tkinter
    from app.gui import SpeechApp
    try:
        window = SpeechApp()
    except tkinter.TclError as e:
        pytest.skip(f"no usable Tk display: {e}")
    yield window
    window._on_close()


def pump(app, seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        time.sleep(0.01)


def test_models_and_hooks(app):
    changed, started = [], []
    app.on_model_changed, app.on_start_recording = changed.append, lambda: started.append(1)
    app.set_models(["LSTM (custom)", "Whisper (pretrained)"], selected="Whisper (pretrained)")
    assert app.selected_model == "Whisper (pretrained)"
    app._model_selected("LSTM (custom)")
    app._mic_clicked()
    assert changed == ["LSTM (custom)"] and started == [1]


def test_recording_and_processing_states(app):
    app.set_recording(True)
    assert "Stop" in app._mic_btn.cget("text") and app._upload_btn.cget("state") == "disabled"
    app.set_recording(False)
    app.set_processing(True, "Loading…")
    assert app._mic_btn.cget("state") == "disabled" and app._proc_label.cget("text") == "Loading…"
    app.set_processing(False)
    assert app._mic_btn.cget("state") == "normal"


def test_result_and_history(app):
    before = len(app.history.get_children())
    app._expected_var.set("PLAY")
    assert app.expected_command == "PLAY"
    app.show_result(RecognitionResult("Whisper (pretrained)", "شغل الأغنية", "PLAY", 0.92, 310.0), 420.0, "PLAY")
    assert app._command.cget("text") == "PLAY" and app._conf_label.cget("text") == "confidence 92%"
    row = app.history.item(app.history.get_children()[0], "values")
    assert len(app.history.get_children()) == before + 1 and row[3] == "PLAY" and row[-1] == "✓"
    scores = {"PLAY": 0.3, "PAUSE": 0.05, "NEXT": 0.05, "PREVIOUS": 0.05, "VOLUME_UP": 0.05,
              "VOLUME_DOWN": 0.05, "UNKNOWN": 0.45}
    app.show_result(RecognitionResult("CNN (custom)", "", None, 0.45, 5.0, scores), 9.0, "PLAY")
    assert app._command.cget("text") == "not understood"
    row = app.history.item(app.history.get_children()[0], "values")
    assert row[-1] == "✗" and "not one of the 6" in row[2]
    assert app._score_rows["UNKNOWN"][1].cget("text") == "45%" and "Probability" in app._scores_title.cget("text")
    app.show_result(RecognitionResult("LSTM (custom)", "", "PLAY", 0.9, 5.0, {**scores, "PLAY": 0.9, "UNKNOWN": 0.0}), 9.0)
    assert "شغل" in app.history.item(app.history.get_children()[0], "values")[2]


def test_post_runs_on_ui_thread(app):
    seen = []
    threading.Thread(target=lambda: app.post(lambda: seen.append(threading.current_thread().name))).start()
    pump(app, 0.3)
    assert seen == [threading.main_thread().name]
