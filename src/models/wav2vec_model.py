"""Wav2Vec 2.0 with a CTC head fine-tuned for Arabic.

Also the shared CTC implementation used by hubert_model.py and xlsr_model.py: all three are
self-supervised speech encoders plus a linear CTC layer over characters, decoded greedily.
"""
from src.models._common import (ModelLoadError, Stopwatch, Transcription, pick_device,
                                prepare_audio, TARGET_SAMPLE_RATE)

DEFAULT_CHECKPOINT = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
ARABIC_PROBE = set("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")


class CTCTranscriber:
    name = "ctc"
    expected_model_types: tuple[str, ...] = ()  # empty means any

    def __init__(self, checkpoint: str, device: str | None = None):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        self.checkpoint = checkpoint
        self.device = pick_device(device)
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        try:
            self.processor = AutoProcessor.from_pretrained(checkpoint)
            self.model = AutoModelForCTC.from_pretrained(checkpoint, dtype=self.dtype)
        except Exception as e:
            raise ModelLoadError(f"Could not load CTC checkpoint '{checkpoint}': {e}") from e
        self._verify()
        self.model.to(self.device).eval()

    def _verify(self):
        """Loading weights is not enough: the checkpoint must be able to write Arabic."""
        cfg = self.model.config
        if not any(a.endswith("ForCTC") for a in (cfg.architectures or [])):
            raise ModelLoadError(f"'{self.checkpoint}' has no CTC transcription head "
                                 f"(architectures={cfg.architectures}).")
        if self.expected_model_types and cfg.model_type not in self.expected_model_types:
            raise ModelLoadError(f"'{self.checkpoint}' is a {cfg.model_type} model, "
                                 f"expected {self.expected_model_types}.")
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            raise ModelLoadError(f"'{self.checkpoint}' has no tokenizer to turn CTC output into text.")
        vocab = tokenizer.get_vocab()
        missing = ARABIC_PROBE - set(vocab)
        if missing:
            raise ModelLoadError(f"'{self.checkpoint}' tokenizer lacks Arabic letters: {''.join(sorted(missing))}")
        # Added special tokens (<s>, </s>) sit above the base vocabulary and are never emitted by CTC.
        if tokenizer.vocab_size > self.model.lm_head.out_features:
            raise ModelLoadError(f"'{self.checkpoint}' tokenizer ({tokenizer.vocab_size} tokens) does not match "
                                 f"its CTC head ({self.model.lm_head.out_features} outputs).")

    def transcribe(self, audio, sample_rate: int | None = None) -> Transcription:
        import torch
        waveform = prepare_audio(audio, sample_rate)
        with Stopwatch(self.device) as sw, torch.inference_mode():
            inputs = self.processor(waveform, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
            logits = self.model(inputs.input_values.to(self.device, self.dtype)).logits
            if self.dtype == torch.float16 and not torch.isfinite(logits).all():
                # float16 overflow (hubert-large outputs all NaN): switch to float32 for good and redo
                self.model.float(); self.dtype = torch.float32
                logits = self.model(inputs.input_values.to(self.device, self.dtype)).logits
            ids = torch.argmax(logits, dim=-1)
            text = self.processor.batch_decode(ids)[0].strip()
        return Transcription(text, self.name, self.checkpoint, sw.ms, len(waveform) / TARGET_SAMPLE_RATE)


class Wav2VecTranscriber(CTCTranscriber):
    name = "wav2vec2"
    expected_model_types = ("wav2vec2",)

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        super().__init__(checkpoint, device)
