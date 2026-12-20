"""OpenAI Whisper (encoder-decoder) configured for Arabic transcription.

Sizes and float32 GPU memory for the weights: tiny 39M (~0.15 GB), base 74M (~0.3 GB),
small 244M (~1 GB), medium 769M (~3 GB), large-v3-turbo 809M (~3.2 GB), large-v3 1.55B (~6 GB).
On a 4 GB GPU, small is the default; medium and large-v3-turbo only just fit.
"""
import numpy as np

from src.models._common import (ModelLoadError, Stopwatch, Transcription, pick_device,
                                prepare_audio, TARGET_SAMPLE_RATE)

DEFAULT_CHECKPOINT = "openai/whisper-small"
CHUNK_SECONDS = 30  # Whisper's fixed input window


class WhisperTranscriber:
    name = "whisper"

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.checkpoint = checkpoint
        self.device = pick_device(device)
        # float32 even on GPU: in float16 Whisper outputs only "!!!!" (NaN) on Turing cards such as the T1200
        self.dtype = torch.float32
        try:
            self.processor = WhisperProcessor.from_pretrained(checkpoint)
            self.model = WhisperForConditionalGeneration.from_pretrained(
                checkpoint, dtype=self.dtype).to(self.device).eval()
        except Exception as e:
            raise ModelLoadError(f"Could not load Whisper checkpoint '{checkpoint}': {e}") from e

    def transcribe(self, audio, sample_rate: int | None = None) -> Transcription:
        import torch
        waveform = prepare_audio(audio, sample_rate)
        step = CHUNK_SECONDS * TARGET_SAMPLE_RATE
        chunks = [waveform[i:i + step] for i in range(0, len(waveform), step)]
        with Stopwatch(self.device) as sw, torch.inference_mode():
            texts = []
            for chunk in chunks:
                feats = self.processor(chunk, sampling_rate=TARGET_SAMPLE_RATE,
                                       return_tensors="pt").input_features
                ids = self.model.generate(feats.to(self.device, self.dtype),
                                          language="ar", task="transcribe", max_new_tokens=225)
                texts.append(self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return Transcription(" ".join(t for t in texts if t), self.name, self.checkpoint,
                             sw.ms, len(waveform) / TARGET_SAMPLE_RATE)
