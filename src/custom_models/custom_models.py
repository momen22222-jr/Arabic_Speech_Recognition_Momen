"""One entry point for the trained custom command classifiers.

    from src.custom_models.custom_models import load_custom_model, available_custom_models
    p = load_custom_model("cnn").predict_audio("clip.wav")          # or (samples, sample_rate=44100)
    p.command      # 'PLAY' ... or None (UNKNOWN / below MIN_CONFIDENCE)
    p.confidence, p.inference_time_ms

Weights live in models_saved/ (created by python -m src.custom_models.train_custom_models).
"""
from pathlib import Path

from src.preprocessing.dataset_loader import ROOT

MODELS_DIR = ROOT / "models_saved"
CUSTOM_MODELS = {
    "svm": ("src.custom_models.svm_model", "SVMClassifier", "svm.joblib"),
    "hmm": ("src.custom_models.hmm_model", "HMMClassifier", "hmm.joblib"),
    "cnn": ("src.custom_models.cnn_model", "CNNClassifier", "cnn.pt"),
    "lstm": ("src.custom_models.lstm_model", "LSTMClassifier", "lstm.pt"),
}
_cache = {}


def available_custom_models() -> list[str]:
    """Models whose trained weights exist."""
    return [n for n, (_, _, f) in CUSTOM_MODELS.items() if (MODELS_DIR / f).exists()]


def model_class(name):
    import importlib
    module, cls, _ = CUSTOM_MODELS[name]
    return getattr(importlib.import_module(module), cls)


def weights_path(name) -> Path:
    return MODELS_DIR / CUSTOM_MODELS[name][2]


def load_custom_model(name):
    if name not in CUSTOM_MODELS:
        raise ValueError(f"Unknown custom model '{name}'. Choose from: {list(CUSTOM_MODELS)}")
    if name not in _cache:
        path = weights_path(name)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train first: python -m src.custom_models.train_custom_models")
        _cache[name] = model_class(name).load(path)
    return _cache[name]
