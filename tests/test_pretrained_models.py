"""Tests for the pretrained ASR wrappers.

Fast tests always run. Tests that download and run the real models (several GB) only run with:
    $env:RUN_MODEL_TESTS = "1"; pytest tests/test_pretrained_models.py      (PowerShell)
    RUN_MODEL_TESTS=1 pytest tests/test_pretrained_models.py                (bash)
"""
import os
import re

import numpy as np
import pytest

from src.models._common import UnsupportedAudioError, prepare_audio
from src.models.pretrained_models import ModelLoadError, available_models, load_model, unload_all
from src.preprocessing.dataset_loader import load_manifest

ARABIC = re.compile(r"[ء-ي]")
run_models = pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1",
                                reason="set RUN_MODEL_TESTS=1 to download and run the models")


def test_registry_has_all_four_models():
    assert set(available_models()) == {"whisper", "wav2vec2", "hubert", "xlsr"}


def test_unknown_model_is_a_clear_error():
    with pytest.raises(ModelLoadError, match="Unknown model"):
        load_model("not-a-model")


def test_unsupported_audio_inputs(tmp_path):
    text_file = tmp_path / "notes.txt"
    text_file.write_text("hello")
    with pytest.raises(UnsupportedAudioError, match="Unsupported audio format"):
        prepare_audio(text_file)
    with pytest.raises(UnsupportedAudioError, match="does not exist"):
        prepare_audio(tmp_path / "missing.wav")
    with pytest.raises(UnsupportedAudioError, match="sample_rate is required"):
        prepare_audio(np.zeros(16000, dtype=np.float32))
    with pytest.raises(UnsupportedAudioError, match="input type"):
        prepare_audio(12345)
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not really a wav file")
    with pytest.raises(UnsupportedAudioError, match="Could not read audio"):
        prepare_audio(corrupt)


def test_numpy_audio_is_resampled_to_16k():
    one_second_44k = (0.1 * np.sin(np.linspace(0, 880 * np.pi, 44100))).astype(np.float32)
    out = prepare_audio(one_second_44k, sample_rate=44100)
    assert out.ndim == 1 and abs(len(out) - 16000) <= 1


def _tiny_checkpoint(tmp_path, letters, with_ctc_head=True):
    """Save a tiny random wav2vec2 model + tokenizer locally (no download)."""
    import json
    transformers = pytest.importorskip("transformers")
    vocab = {"<pad>": 0, "<unk>": 1, "|": 2, **{c: i + 3 for i, c in enumerate(letters)}}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    tok = transformers.Wav2Vec2CTCTokenizer(str(tmp_path / "vocab.json"))
    fe = transformers.Wav2Vec2FeatureExtractor()
    transformers.Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok).save_pretrained(tmp_path)
    cfg = transformers.Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        conv_dim=(8, 8), conv_stride=(5, 2), conv_kernel=(10, 3), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2, vocab_size=len(vocab))
    cls = transformers.Wav2Vec2ForCTC if with_ctc_head else transformers.Wav2Vec2Model
    cls(cfg).save_pretrained(tmp_path)
    return str(tmp_path)


def test_ctc_checks_accept_an_arabic_ctc_model(tmp_path):
    from src.models.wav2vec_model import ARABIC_PROBE, CTCTranscriber
    ckpt = _tiny_checkpoint(tmp_path, sorted(ARABIC_PROBE))
    r = CTCTranscriber(ckpt, device="cpu").transcribe(np.zeros(16000, np.float32), sample_rate=16000)
    assert isinstance(r.text, str)  # random weights: any text is fine, it must just run


def test_ctc_checks_reject_model_without_ctc_head(tmp_path):
    # A bare encoder loads into AutoModelForCTC with a random head; it must be refused.
    from src.models.wav2vec_model import ARABIC_PROBE, CTCTranscriber
    ckpt = _tiny_checkpoint(tmp_path, sorted(ARABIC_PROBE), with_ctc_head=False)
    with pytest.raises(ModelLoadError, match="no CTC transcription head"):
        CTCTranscriber(ckpt, device="cpu")


def test_ctc_checks_reject_non_arabic_tokenizer(tmp_path):
    from src.models.wav2vec_model import CTCTranscriber
    ckpt = _tiny_checkpoint(tmp_path, list("abcdefghijklmnopqrstuvwxyz"))
    with pytest.raises(ModelLoadError, match="lacks Arabic letters"):
        CTCTranscriber(ckpt, device="cpu")


def test_hubert_slot_rejects_a_wav2vec2_checkpoint(tmp_path):
    from src.models.hubert_model import HubertTranscriber
    from src.models.wav2vec_model import ARABIC_PROBE
    ckpt = _tiny_checkpoint(tmp_path, sorted(ARABIC_PROBE))
    with pytest.raises(ModelLoadError, match="expected"):
        HubertTranscriber(ckpt, device="cpu")


@run_models
@pytest.mark.parametrize("name", ["whisper", "wav2vec2", "hubert", "xlsr"])
def test_model_transcribes_arabic(name):
    clip = load_manifest("test").iloc[0]
    try:
        r = load_model(name).transcribe(clip.audio_path)
        assert ARABIC.search(r.text), f"{name} produced no Arabic text: {r.text!r}"
        assert r.model == name and r.inference_time_ms > 0 and r.audio_duration_s > 0
        # Same clip as a numpy array at another sample rate (the microphone path).
        import librosa
        y, sr = librosa.load(clip.audio_path, sr=22050)
        assert ARABIC.search(load_model(name).transcribe(y, sample_rate=sr).text)
    finally:
        unload_all()
