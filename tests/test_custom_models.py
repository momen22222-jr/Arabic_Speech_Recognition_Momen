"""Tests for the custom command classifiers.

The fast tests train each model on tiny synthetic "commands" (a different tone pattern per
class), so they need no dataset. The last test checks the real trained weights in
models_saved/ on the real test voices, and is skipped until train_custom_models has run.
"""
import numpy as np
import pytest

from src.custom_models.base import LABELS, CommandPrediction
from src.custom_models.feature_extraction import FEATURE_FUNCS, SR, add_noise, augment, log_mel_image, mfcc_sequence, trim


def _toy_clip(label_idx, rng):
    """Two tones whose frequencies depend on the class, with random length and noise."""
    n = int(SR * rng.uniform(0.6, 1.2))
    t = np.arange(n) / SR
    f1, f2 = 200 + 120 * label_idx, 900 + 150 * label_idx
    half = n // 2
    wave = np.concatenate([np.sin(2 * np.pi * f1 * t[:half]), np.sin(2 * np.pi * f2 * t[half:])])
    return add_noise(0.3 * wave.astype(np.float32), 25, rng)


@pytest.fixture(scope="module")
def toy_data():
    rng = np.random.default_rng(0)
    def make(n_per_class):
        waves, labels = [], []
        for i, l in enumerate(LABELS):
            for _ in range(n_per_class):
                waves.append(_toy_clip(i, rng)); labels.append(l)
        return waves, labels
    return make(10), make(4)


def test_feature_shapes():
    rng = np.random.default_rng(1)
    w = _toy_clip(0, rng)
    assert FEATURE_FUNCS["stats"](w).shape == (208,)
    assert mfcc_sequence(w).shape[1] == 39
    assert log_mel_image(w).shape == (64, 160)
    assert log_mel_image(np.tile(w, 6)).shape == (64, 160)       # long clips are cropped
    assert mfcc_sequence(w[:800]).shape[1] == 39                   # very short clips still work


def test_trim_and_augment_keep_audio_valid():
    rng = np.random.default_rng(2)
    w = np.concatenate([np.zeros(SR // 2, np.float32), _toy_clip(3, rng), np.zeros(SR // 2, np.float32)])
    assert len(trim(w)) < len(w)
    a = augment(w, rng)
    assert a.dtype == np.float32 and np.isfinite(a).all() and len(a) > SR // 2


@pytest.mark.parametrize("name", ["svm", "hmm", "cnn", "lstm"])
def test_classifier_learns_toy_commands_and_round_trips(name, toy_data, tmp_path):
    if name in ("cnn", "lstm"):
        pytest.importorskip("torch")
    from src.custom_models.custom_models import model_class
    (tr_w, tr_y), (va_w, va_y) = toy_data
    cls = model_class(name)
    Xtr = [FEATURE_FUNCS[cls.feature](w) for w in tr_w]
    Xva = [FEATURE_FUNCS[cls.feature](w) for w in va_w]
    if name in ("cnn", "lstm"):
        model = cls(device="cpu").fit(Xtr, tr_y, Xva, va_y, epochs=25, patience=25)
    else:
        model = cls().fit(Xtr, tr_y, Xva, va_y)
    proba = model.predict_proba(Xva)
    assert proba.shape == (len(Xva), len(LABELS)) and np.allclose(proba.sum(1), 1, atol=1e-4)
    acc = np.mean(np.array(LABELS)[proba.argmax(1)] == np.array(va_y))
    assert acc >= 0.7, f"{name} only reached {acc:.0%} on separable toy data"

    path = tmp_path / f"{name}.bin"
    model.save(path)
    loaded = cls.load(path, device="cpu") if name in ("cnn", "lstm") else cls.load(path)
    assert np.allclose(loaded.predict_proba(Xva), proba, atol=1e-5)

    pred = loaded.predict_audio(va_w[0], sample_rate=SR)
    assert isinstance(pred, CommandPrediction) and pred.label in LABELS
    assert pred.command is None or pred.command == pred.label != "UNKNOWN"


def test_unknown_custom_model_name():
    from src.custom_models.custom_models import load_custom_model
    with pytest.raises(ValueError, match="Unknown custom model"):
        load_custom_model("transformer")


def test_trained_models_on_real_test_voices():
    from src.custom_models.custom_models import available_custom_models, load_custom_model
    from src.custom_models.train_custom_models import MANIFEST, load_command_manifest
    if not MANIFEST.exists() or not available_custom_models():
        pytest.skip("run generate_command_dataset and train_custom_models first")
    test = load_command_manifest("test")
    test = test[test.source == "tts"].groupby("label").head(3)   # 3 clips per class
    for name in available_custom_models():
        model = load_custom_model(name)
        correct = sum(model.predict_audio(p).label == l for p, l in zip(test.audio_file, test.label))
        assert correct / len(test) >= 0.5, f"{name}: {correct}/{len(test)} correct on unseen voices"
