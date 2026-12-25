import numpy as np
from src.preprocessing.text_preprocessing import normalize_arabic_text
from src.preprocessing.audio_preprocessing import load_and_preprocess_audio
from src.preprocessing.feature_extraction import extract_features
from src.evaluation.metrics import calculate_metrics

def test_arabic_normalization():
    assert normalize_arabic_text("إِنَّ الْعَرَبِيَّةَ") == "ان العربية"

def test_audio_dict_resampling_and_mono():
    sr = 22050
    t = np.linspace(0, 1, sr, endpoint=False)
    audio = np.stack([0.2*np.sin(2*np.pi*440*t), 0.2*np.sin(2*np.pi*440*t)])
    y, new_sr, duration = load_and_preprocess_audio({"array": audio, "sampling_rate": sr})
    assert new_sr == 16000 and y.ndim == 1
    assert abs(duration-1.0) < 0.03
    assert np.max(np.abs(y)) <= 0.951

def test_feature_extraction_shapes_and_finite():
    sr=16000; t=np.linspace(0,1,sr,endpoint=False)
    y=(0.2*np.sin(2*np.pi*440*t)).astype(np.float32)
    features,mfcc,mel=extract_features(y,sr)
    assert len(features)==208 and mfcc.shape[0]==40 and mel.shape[0]==64
    assert np.isfinite(list(features.values())).all()

def test_metrics_perfect_match():
    m=calculate_metrics(["مرحبا بالعالم"],["مرحبا بالعالم"])
    assert m["wer_percent"]==0 and m["cer_percent"]==0 and m["exact_match_percent"]==100

def test_manifest_paths_are_portable():
    from pathlib import Path
    import pandas as pd
    from src.preprocessing.dataset_loader import MANIFEST, load_manifest
    raw = pd.read_csv(MANIFEST)
    assert not any(Path(p).is_absolute() for p in raw.audio_path)
    test = load_manifest("test")
    assert len(test) and set(test.split) == {"test"}
    assert all(Path(p).exists() for p in test.audio_path)
    assert all(Path(p).exists() for p in test.feature_path)
