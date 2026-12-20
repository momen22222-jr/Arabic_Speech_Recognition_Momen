"""HuBERT with an Arabic CTC head.

Default: facebook/hubert-large-ll60k fine-tuned on Common Voice 7.0 Arabic (train split).
Alternative for Egyptian Arabic: omarxadel/hubert-large-arabic-egyptian (MGB-3 + Egyptian
conversational speech), pass it as checkpoint=. Note asafaya/hubert-large-arabic-transcribe is a bare HubertModel
with no transcription head, so it cannot be used here as-is.
"""
from src.models.wav2vec_model import CTCTranscriber

DEFAULT_CHECKPOINT = "jonatasgrosman/exp_w2v2t_ar_hubert_s290"


class HubertTranscriber(CTCTranscriber):
    name = "hubert"
    expected_model_types = ("hubert",)

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        super().__init__(checkpoint, device)
