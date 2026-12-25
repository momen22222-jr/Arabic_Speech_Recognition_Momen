"""Transcribe the Common Voice test split with each pretrained model and score it with Momen's metrics.

    python -m src.models.run_pretrained_eval                      # all models, test split
    python -m src.models.run_pretrained_eval --models whisper --checkpoint openai/whisper-large-v3-turbo

Writes (re-running a model replaces only that model's rows):
    outputs/results/pretrained_predictions.csv  one row per clip, columns Momen's evaluate_csv reads
    outputs/results/pretrained_results.csv      one row per model: WER, CER, timing
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.evaluation.metrics import calculate_metrics
from src.models.pretrained_models import available_models, load_model, unload_all
from src.preprocessing.dataset_loader import ROOT, load_manifest

RESULTS = ROOT / "outputs" / "results"
PREDICTIONS_CSV = RESULTS / "pretrained_predictions.csv"
RESULTS_CSV = RESULTS / "pretrained_results.csv"


def label_for(model_name: str, checkpoint: str) -> str:
    return f"{model_name} ({checkpoint.split('/')[-1]})"


def evaluate_model(name, clips, checkpoint=None):
    t0 = time.perf_counter()
    transcriber = load_model(name, checkpoint)
    load_s = time.perf_counter() - t0
    label = label_for(name, transcriber.checkpoint)
    transcriber.transcribe(clips.audio_path.iloc[0])  # warm-up: first call includes CUDA setup
    rows = []
    for clip in tqdm(clips.itertuples(), total=len(clips), desc=label):
        r = transcriber.transcribe(clip.audio_path)
        rows.append({"model": label, "checkpoint": r.checkpoint, "sample_id": clip.sample_id,
                     "reference": clip.transcript, "prediction": r.text,
                     "inference_time_ms": round(r.inference_time_ms, 1),
                     "audio_duration_s": round(r.audio_duration_s, 3),
                     "accent": clip.accent, "gender": clip.gender})
    preds = pd.DataFrame(rows)
    m = calculate_metrics(preds.reference.tolist(), preds.prediction.fillna("").tolist())
    summary = {
        "model": label, "checkpoint": transcriber.checkpoint, "device": transcriber.device,
        "samples": m["samples"], "wer_percent": round(m["wer_percent"], 2),
        "cer_percent": round(m["cer_percent"], 2),
        "exact_match_percent": round(m["exact_match_percent"], 2),
        "mean_inference_ms": round(preds.inference_time_ms.mean(), 1),
        "median_inference_ms": round(preds.inference_time_ms.median(), 1),
        "real_time_factor": round(preds.inference_time_ms.sum() / 1000 / preds.audio_duration_s.sum(), 4),
        "load_time_s": round(load_s, 1),
    }
    unload_all()  # free the GPU before the next model
    return preds, summary


def merge_into(path: Path, new: pd.DataFrame, labels) -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.model.isin(labels)], new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8")
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=available_models(), choices=available_models())
    ap.add_argument("--checkpoint", default=None, help="Override the checkpoint (only with one model).")
    ap.add_argument("--split", default="official_test",
                    help="official_test (Common Voice's own test split, 973 speakers) or test (Momen's split).")
    a = ap.parse_args()
    if a.checkpoint and len(a.models) != 1:
        ap.error("--checkpoint needs exactly one model in --models")

    clips = load_manifest(a.split)
    print(f"{len(clips)} clips from the {a.split} split")

    RESULTS.mkdir(parents=True, exist_ok=True)
    results = None
    for name in a.models:
        preds, summary = evaluate_model(name, clips, a.checkpoint)
        print(f"  {summary['model']}: WER {summary['wer_percent']}%  CER {summary['cer_percent']}%  "
              f"{summary['mean_inference_ms']} ms/clip")
        # save after every model, so one failure (e.g. a download) doesn't lose the others
        merge_into(PREDICTIONS_CSV, preds, [summary["model"]])
        results = merge_into(RESULTS_CSV, pd.DataFrame([summary]), [summary["model"]])
    print(results.sort_values("wer_percent").to_string(index=False))
    print(f"Saved {PREDICTIONS_CSV}\nSaved {RESULTS_CSV}")


if __name__ == "__main__":
    main()
