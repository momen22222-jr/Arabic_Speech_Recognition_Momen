"""Audio loading, mono conversion, resampling, peak normalization and WAV export."""
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf

TARGET_SAMPLE_RATE = 16_000

def load_and_preprocess_audio(audio_source, target_sr: int = TARGET_SAMPLE_RATE,
                              peak: float = 0.95):
    """Accept a file path or Hugging Face Audio feature dict."""
    if isinstance(audio_source, dict):
        audio_array = audio_source.get("array")
        source_sr = audio_source.get("sampling_rate")
        if audio_array is None or source_sr is None:
            path = audio_source.get("path")
            if not path:
                raise ValueError("Audio dictionary has neither array nor path.")
            waveform, source_sr = librosa.load(str(path), sr=None, mono=True)
        else:
            waveform = np.asarray(audio_array, dtype=np.float32)
            # HF audio may be [channels, samples] or [samples, channels].
            if waveform.ndim == 2:
                if waveform.shape[0] <= 8:
                    waveform = np.mean(waveform, axis=0)
                else:
                    waveform = np.mean(waveform, axis=1)
            elif waveform.ndim != 1:
                raise ValueError(f"Unsupported audio shape: {waveform.shape}")
    else:
        path = Path(str(audio_source))
        if not path.exists():
            raise FileNotFoundError(f"Audio file does not exist: {path}")
        waveform, source_sr = librosa.load(str(path), sr=None, mono=True)

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise ValueError("Audio file is empty.")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("Audio contains NaN or infinite values.")
    if int(source_sr) != int(target_sr):
        waveform = librosa.resample(waveform, orig_sr=int(source_sr), target_sr=target_sr)
    max_amplitude = float(np.max(np.abs(waveform)))
    if max_amplitude > 0:
        waveform = waveform * (peak / max_amplitude)
    return waveform.astype(np.float32), target_sr, len(waveform) / float(target_sr)

def save_wav(waveform, output_path, sample_rate: int = TARGET_SAMPLE_RATE):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), waveform, sample_rate, subtype="PCM_16")
    return str(output_path)
