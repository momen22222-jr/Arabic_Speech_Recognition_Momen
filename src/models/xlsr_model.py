"""XLS-R (wav2vec 2.0 pretrained on 436k hours in 128 languages) with an Arabic CTC head.

Default: facebook/wav2vec2-xls-r-300m fine-tuned on Common Voice 7.0 Arabic.
XLS-R uses the wav2vec2 architecture, so it shares the CTC implementation; what differs from
the Wav2Vec 2.0 slot is the pretraining (XLS-R 128 languages vs XLSR-53 53 languages).
"""
from src.models.wav2vec_model import CTCTranscriber

DEFAULT_CHECKPOINT = "AndrewMcDowell/wav2vec2-xls-r-300m-arabic"


class XLSRTranscriber(CTCTranscriber):
    name = "xlsr"
    expected_model_types = ("wav2vec2",)

    def __init__(self, checkpoint: str = DEFAULT_CHECKPOINT, device: str | None = None):
        super().__init__(checkpoint, device)
