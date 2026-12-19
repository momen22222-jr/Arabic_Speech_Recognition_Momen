"""Fixed-length statistical MFCC and log-Mel features for classical ML models."""
from pathlib import Path
import numpy as np
import librosa

def extract_features(waveform, sample_rate: int = 16_000,
                     n_mfcc: int = 40, n_mels: int = 64):
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise ValueError("Cannot extract features from empty audio.")

    mfcc = librosa.feature.mfcc(
        y=waveform, sr=sample_rate, n_mfcc=n_mfcc,
        n_fft=1024, hop_length=256
    )
    mel_power = librosa.feature.melspectrogram(
        y=waveform, sr=sample_rate, n_fft=1024,
        hop_length=256, n_mels=n_mels, power=2.0
    )
    log_mel = librosa.power_to_db(mel_power, ref=np.max)

    # Mean and standard deviation across time create fixed-size vectors.
    result = {}
    for i, value in enumerate(np.mean(mfcc, axis=1)):
        result[f"mfcc_{i:02d}_mean"] = float(value)
    for i, value in enumerate(np.std(mfcc, axis=1)):
        result[f"mfcc_{i:02d}_std"] = float(value)
    for i, value in enumerate(np.mean(log_mel, axis=1)):
        result[f"mel_{i:02d}_mean"] = float(value)
    for i, value in enumerate(np.std(log_mel, axis=1)):
        result[f"mel_{i:02d}_std"] = float(value)

    return result, mfcc.astype(np.float32), log_mel.astype(np.float32)

def save_feature_arrays(mfcc, log_mel, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, mfcc=mfcc, log_mel=log_mel)
    return str(output_path)
