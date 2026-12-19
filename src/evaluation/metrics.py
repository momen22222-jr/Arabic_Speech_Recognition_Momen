"""Arabic ASR WER/CER and exact-match metrics."""
from jiwer import wer, cer
from src.preprocessing.text_preprocessing import normalize_arabic_text

def calculate_metrics(references, predictions):
    if len(references) != len(predictions): raise ValueError("References and predictions must have equal length.")
    if not references: raise ValueError("At least one pair is required.")
    refs = [normalize_arabic_text(x) for x in references]
    preds = [normalize_arabic_text(x) for x in predictions]
    w, c = float(wer(refs, preds)), float(cer(refs, preds))
    return {"samples": len(refs), "wer": w, "wer_percent": 100*w,
            "cer": c, "cer_percent": 100*c,
            "exact_match_percent": 100*sum(a==b for a,b in zip(refs,preds))/len(refs)}
