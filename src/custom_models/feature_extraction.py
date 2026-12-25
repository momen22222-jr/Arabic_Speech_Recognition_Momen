"""Features for the custom command classifiers (Moaz's part).

Built on Momen's preprocessing (mono, 16 kHz, peak-normalised) plus silence trimming, which
matters for microphone recordings that start and end with silence.

    SVM   -> stats_vector(): Momen's 208 statistics (40 MFCC + 64 log-Mel, mean and std)
    HMM   -> mfcc_sequence(): (frames, 39) = 13 MFCC + deltas + delta-deltas, per-utterance CMVN
    LSTM  -> mfcc_sequence()
    CNN   -> log_mel_image(): (64, 160) log-Mel "image", padded/cropped to ~2.6 s
"""
import numpy as np
import librosa

from src.preprocessing.audio_preprocessing import TARGET_SAMPLE_RATE as SR, load_and_preprocess_audio
from src.preprocessing.feature_extraction import extract_features

N_FFT, HOP = 1024, 256          # same framing as Momen's features
N_MELS, CNN_FRAMES = 64, 160    # 160 hops of 16 ms = 2.56 s
N_MFCC_SEQ = 13
TRIM_DB = 15  # 30 kept room noise in mic clips, so they looked like the long Common Voice UNKNOWN clips


def load_clip(audio, sample_rate=None) -> np.ndarray:
    """Path or numpy array -> trimmed 16 kHz mono float32 waveform."""
    if isinstance(audio, np.ndarray):
        wave, _, _ = load_and_preprocess_audio({"array": audio, "sampling_rate": sample_rate or SR})
    else:
        wave, _, _ = load_and_preprocess_audio(str(audio))
    return trim(wave)


def trim(wave: np.ndarray) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(wave, top_db=TRIM_DB, frame_length=N_FFT, hop_length=HOP)
    return trimmed if len(trimmed) >= SR // 10 else wave  # keep near-silent clips as they are


def add_noise(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = np.mean(wave ** 2) + 1e-12
    noise = rng.standard_normal(len(wave)).astype(np.float32)
    noise *= np.sqrt(power / (10 ** (snr_db / 10)) / np.mean(noise ** 2))
    return (wave + noise).astype(np.float32)


def augment(wave: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-only variation: speed, gain, background noise, leading/trailing silence."""
    rate = rng.uniform(0.88, 1.12)
    wave = librosa.effects.time_stretch(wave, rate=rate)
    wave = wave * rng.uniform(0.5, 1.0)
    if rng.random() < 0.7:
        wave = add_noise(wave, rng.uniform(5, 30), rng)
    pad = rng.integers(0, SR // 5, size=2)
    wave = np.pad(wave, pad)
    return wave.astype(np.float32)


def stats_vector(wave: np.ndarray) -> np.ndarray:
    feats, _, _ = extract_features(wave, SR)
    return np.fromiter(feats.values(), dtype=np.float32)


def mfcc_sequence(wave: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=wave, sr=SR, n_mfcc=N_MFCC_SEQ, n_fft=N_FFT, hop_length=HOP)
    width = min(9, mfcc.shape[1] - (1 - mfcc.shape[1] % 2))  # delta needs an odd width <= frames
    if width >= 3:
        d1 = librosa.feature.delta(mfcc, width=width)
        d2 = librosa.feature.delta(mfcc, order=2, width=width)
    else:
        d1 = d2 = np.zeros_like(mfcc)
    seq = np.vstack([mfcc, d1, d2]).T
    seq = (seq - seq.mean(0)) / (seq.std(0) + 1e-6)
    return seq.astype(np.float32)


def log_mel_image(wave: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(y=wave, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    img = librosa.power_to_db(mel, ref=np.max)
    img = (img - img.mean()) / (img.std() + 1e-6)
    if img.shape[1] >= CNN_FRAMES:
        return img[:, :CNN_FRAMES].astype(np.float32)
    out = np.full((N_MELS, CNN_FRAMES), img.min(), dtype=np.float32)
    out[:, :img.shape[1]] = img
    return out


FEATURE_FUNCS = {"stats": stats_vector, "mfcc_seq": mfcc_sequence, "log_mel": log_mel_image}
