"""Evaluate prediction CSVs. Required columns: reference,prediction.
Optional: model,inference_time_ms,command_reference,command_prediction.
"""
import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from src.evaluation.metrics import calculate_metrics

def evaluate_csv(input_csv, output_json=None):
    df = pd.read_csv(input_csv)
    if not {"reference","prediction"}.issubset(df.columns):
        raise ValueError("CSV needs reference,prediction columns.")
    df = df.dropna(subset=["reference","prediction"])
    groups = df.groupby("model", dropna=False) if "model" in df.columns else [("all_predictions", df)]
    result = {"input_file": str(input_csv), "models": {}}
    for name, part in groups:
        item = calculate_metrics(part.reference.astype(str).tolist(), part.prediction.astype(str).tolist())
        if "inference_time_ms" in part.columns:
            times = pd.to_numeric(part.inference_time_ms, errors="coerce").dropna()
            if len(times): item["mean_inference_time_ms"] = float(times.mean())
        if {"command_reference","command_prediction"}.issubset(part.columns):
            valid = part.dropna(subset=["command_reference","command_prediction"])
            if len(valid):
                p,r,f,_ = precision_recall_fscore_support(valid.command_reference.astype(str),
                    valid.command_prediction.astype(str), average="weighted", zero_division=0)
                item["command_classification"] = {
                    "accuracy_percent": float(accuracy_score(valid.command_reference, valid.command_prediction)*100),
                    "precision_weighted_percent": float(p*100),
                    "recall_weighted_percent": float(r*100),
                    "f1_weighted_percent": float(f*100),
                    "report": classification_report(valid.command_reference, valid.command_prediction,
                        output_dict=True, zero_division=0)
                }
        result["models"][str(name)] = item
    out = Path(output_json) if output_json else Path(input_csv).with_name("evaluation_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2)); print(f"Saved: {out}")
    return result

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input", required=True); p.add_argument("--output", default=None)
    a=p.parse_args(); evaluate_csv(a.input,a.output)
