# App: GUI, microphone, command detection, integration (Reem)

```powershell
python main.py --preload   # for a demo/discussion: loads all 8 models first (~30 s), then switching is immediate
python main.py             # each model loads when first selected (5-10 s)
```

![Speech recognition app](../docs/screenshots/app_result.png)

**Left: input.** Pick a model, press the microphone, speak, press again (recording also stops
by itself after 8 s), or upload an audio file. *Expected command* is optional: set it before
speaking during a test and every result is marked ✓ / ✗. *Run all models on the last audio* sends
the same recording through all 8 models, which is the quickest way to compare them live.

**Right: result.** The recognised Arabic text, the detected command with its confidence, the
model time and total response time, and the score of every class. The history table keeps every
recognition of the session.

**What did a custom model hear?** The four custom models are classifiers: they never write words,
they pick one of 7 classes. So for them the window shows the phrase of the class they picked
(«≈ ارفع الصوت»), all 7 class probabilities (the runner-up and the margin show how sure it
really is), and *Play back the last audio* lets everyone hear what was said. For pretrained
models the scores show how well the transcription matches each command's phrases. On the test
set, CNN and LSTM confidences are honest (at 95%+ they are right over 99% of the time), while SVM
and HMM under-state theirs: `outputs/results/confidence_calibration.csv`.

**Real-time testing log.** Every recognition is appended to `outputs/realtime/realtime_log.csv`
(time, source, audio file, model, transcription, command, confidence, model ms, response ms,
expected, correct, every class score), and every microphone recording is saved as `outputs/realtime/rec_*.wav`.
Section 5 of `notebooks/model_comparison.ipynb` turns the log into accuracy and latency per model.

| File | Role |
| --- | --- |
| `gui.py` | `SpeechApp`, the CustomTkinter window (dark palette and Arabic display from Reem's first design). Hooks for the controller; display methods are thread-safe through `post()`. |
| `integration.py` | `VoiceController`: recording, recognition on a background thread, result display, logging, "run all models", and `--preload`. Pretrained models: transcription, then the command detector; custom models: classify directly. Loaded pretrained models wait in RAM and the selected one moves to the GPU (a 4 GB GPU can't hold all four). Errors become messages, never crashes. |
| `microphone.py` | `MicrophoneRecorder`: non-blocking start/stop with `sounddevice` at the device's own rate (resampled later by Momen's preprocessing). If the default device can't be opened it tries the other inputs and skips silent ones; force one with `MIC_DEVICE` (index or name, see `python -m sounddevice`). |
| `command_detector.py` | Arabic text to command. Momen's normalisation plus ة→ه; exact phrase = confidence 1.0, otherwise fuzzy match over word windows (5+ letters only, so «على» never reads as «علي الصوت»). Below 0.75, or a near-tie, means no command. `COMMAND_PHRASES` is also the custom models' training vocabulary. |
| `../main.py` | Entry point. |

Commands: PLAY, PAUSE, NEXT, PREVIOUS, VOLUME_UP, VOLUME_DOWN, plus UNKNOWN for anything else.

Tests: `tests/test_gui_smoke.py` (needs a display), `tests/test_integration.py` (fake window and
microphone), `tests/test_command_detector.py`.
