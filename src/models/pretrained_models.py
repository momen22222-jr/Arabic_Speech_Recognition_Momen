"""One entry point for all pretrained Arabic ASR models.

    from src.models.pretrained_models import load_model, available_models
    result = load_model("whisper").transcribe("clip.wav")   # loads once, then cached
    result = load_model("wav2vec2").transcribe(samples, sample_rate=44100)   # microphone array
    result.text, result.inference_time_ms

Every model returns a Transcription(text, model, checkpoint, inference_time_ms, audio_duration_s).
"""
from src.models._common import ModelLoadError, UnsupportedAudioError  # noqa: F401 re-exported

MODELS = {
    "whisper": ("src.models.whisper_model", "WhisperTranscriber"),
    "wav2vec2": ("src.models.wav2vec_model", "Wav2VecTranscriber"),
    "hubert": ("src.models.hubert_model", "HubertTranscriber"),
    "xlsr": ("src.models.xlsr_model", "XLSRTranscriber"),
}

_cache: dict = {}


def available_models() -> list[str]:
    return list(MODELS)


def load_model(name: str, checkpoint: str | None = None, device: str | None = None):
    """Load (or return the cached) transcriber. checkpoint overrides the model's default."""
    if name not in MODELS:
        raise ModelLoadError(f"Unknown model '{name}'. Choose from: {available_models()}")
    key = (name, checkpoint, device)
    if key not in _cache:
        import importlib
        module_name, class_name = MODELS[name]
        cls = getattr(importlib.import_module(module_name), class_name)
        _cache[key] = cls(checkpoint, device) if checkpoint else cls(device=device)
    return _cache[key]


def activate(name: str | None):
    """Keep only loaded model `name` on the GPU; the other loaded ones wait in RAM (a 4 GB GPU can't
    hold all four). Moving one onto the GPU takes about a second, versus reloading it from disk.
    name=None parks them all."""
    if not _cache:
        return
    import torch
    if not torch.cuda.is_available():
        return
    for (model_name, _, _), t in _cache.items():
        target = "cuda" if model_name == name else "cpu"
        if t.device != target:
            t.model.to(target)
            t.device = target
    torch.cuda.empty_cache()


def unload_all():
    """Free GPU memory, e.g. before switching to a different model on a small GPU."""
    _cache.clear()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass
