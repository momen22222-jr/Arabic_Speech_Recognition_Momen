"""Microphone recording for voice commands (Reem, part C).

    mic = MicrophoneRecorder()
    mic.start()            # non-blocking, records in a background audio thread
    audio, sr = mic.stop() # float32 mono numpy array + its sample rate

Records at the device's own rate; the recognisers resample with Momen's preprocessing.
Recording stops by itself after max_seconds. If the default device can't be opened, other inputs
are tried (silent ones skipped). To force one, set MIC_DEVICE to a device index or name
(python -m sounddevice lists them).
"""
import os
import threading

import numpy as np


class MicrophoneError(RuntimeError):
    """No microphone, access denied by Windows privacy settings, or the device failed."""


class MicrophoneRecorder:
    def __init__(self, max_seconds: float = 8.0, device=None, on_auto_stop=None):
        self.max_seconds = max_seconds
        env = os.environ.get("MIC_DEVICE")
        self.device = device if device is not None else (int(env) if env and env.isdigit() else env or None)
        self.on_auto_stop = on_auto_stop   # called (from the audio thread) when max_seconds is reached
        self.sample_rate = 16_000
        self._chunks, self._stream, self._lock = [], None, threading.Lock()

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise MicrophoneError(f"sounddevice is not available: {e}") from e
        if self.recording:
            return
        self._chunks, recorded = [], [0]

        def callback(indata, frames, time_info, status):
            with self._lock:
                self._chunks.append(indata[:, 0].copy())
            recorded[0] += frames
            if recorded[0] >= self.max_seconds * self.sample_rate and self.on_auto_stop:
                threading.Thread(target=self.on_auto_stop, daemon=True).start()
                raise sd.CallbackStop

        errors = []
        for device in self._candidates(sd):
            try:
                rate = int(sd.query_devices(device, kind="input")["default_samplerate"])
                if device != self.device and not self._has_signal(sd, device, rate):
                    errors.append(f"{device}: silent (nothing plugged in?)")
                    continue
                self.sample_rate = rate
                stream = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                        device=device, callback=callback)
                stream.start()
            except Exception as e:
                errors.append(f"{device}: {e}")
                continue
            self._stream, self.device = stream, device
            return
        raise MicrophoneError("Could not open any microphone. Connect one, check that no other app is using it "
                              "and that microphone access is allowed in Windows Settings.\n"
                              + (errors[0] if errors else "No input devices found."))

    @staticmethod
    def _has_signal(sd, device, rate) -> bool:
        """0.2 s probe: a real microphone always picks up some room noise; an empty jack reads 0 or NaN."""
        probe = sd.rec(int(0.2 * rate), samplerate=rate, channels=1, dtype="float32", device=device)
        sd.wait()
        probe = probe[np.isfinite(probe)]
        return probe.size > 0 and float(np.abs(probe).max()) > 1e-5

    def _candidates(self, sd):
        """The chosen/default device first, then other inputs: shared-mode APIs first, WDM-KS last
        (it still works when the Windows audio service is unavailable to the process)."""
        yield self.device
        order = {"Windows WASAPI": 0, "MME": 1, "Windows DirectSound": 2, "Windows WDM-KS": 3}
        devices = sorted((order.get(sd.query_hostapis(d["hostapi"])["name"], 4),
                          "microphone" not in d["name"].lower(), i)
                         for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0)
        yield from (i for _, _, i in devices if i != self.device)

    def stop(self) -> tuple[np.ndarray, int]:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop(); stream.close()
        with self._lock:
            chunks, self._chunks = self._chunks, []
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        return np.nan_to_num(audio).astype(np.float32), self.sample_rate  # some WDM-KS drivers emit NaN
