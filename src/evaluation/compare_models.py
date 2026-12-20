"""Compare every model (Momen's evaluation, part E).

Two tasks:
  1. Arabic transcription (pretrained models only): WER / CER on the Common Voice test split,
     read from outputs/results/pretrained_results.csv (src.models.run_pretrained_eval).
  2. Voice-command recognition (all 8 models) on the command test split: 6 TTS voices never
     used in training, plus Common Voice test speakers as "UNKNOWN" (not a command).
     Pretrained models: transcription -> app.command_detector. Custom models: classify directly.
     Each clip is also tested with white noise at 10 dB and 0 dB SNR.

    python -m src.evaluation.compare_models                # all models
    python -m src.evaluation.compare_models --models whisper cnn --conditions clean

Outputs: outputs/results/command_predictions.csv, final_evaluation.csv, accuracy_by_dialect.csv,
confidence_calibration.csv (custom models: how often they are right at each stated confidence),
outputs/graphs/compare_*.png
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from app.command_detector import detect_command
from src.custom_models.base import LABELS, UNKNOWN
from src.custom_models.feature_extraction import FEATURE_FUNCS, add_noise, load_clip
from src.preprocessing.audio_preprocessing import TARGET_SAMPLE_RATE as SR
from src.preprocessing.dataset_loader import ROOT

RESULTS, GRAPHS = ROOT / "outputs" / "results", ROOT / "outputs" / "graphs"
PRETRAINED = ["whisper", "wav2vec2", "hubert", "xlsr"]
CUSTOM = ["svm", "hmm", "cnn", "lstm"]
CONDITIONS = {"clean": None, "snr10": 10.0, "snr0": 0.0}


def command_test_clips():
    from src.custom_models.train_custom_models import load_command_manifest
    return load_command_manifest("test")


def noisy(wave, snr, seed):
    return wave if snr is None else add_noise(wave, snr, np.random.default_rng(seed))


def predict_pretrained(name, waves):
    from src.models.pretrained_models import load_model, unload_all
    model = load_model(name)
    model.transcribe(waves[0], SR)  # warm-up
    out = []
    for w in tqdm(waves, desc=name, leave=False):
        t = model.transcribe(w, SR)
        d = detect_command(t.text)
        out.append((d.command or UNKNOWN, d.confidence, t.inference_time_ms, t.text))
    unload_all()
    return out


def predict_custom(name, waves):
    from src.custom_models.custom_models import load_custom_model
    model = load_custom_model(name)
    out = []
    for w in tqdm(waves, desc=name, leave=False):
        t0 = time.perf_counter()
        probs = model.predict_proba([FEATURE_FUNCS[model.feature](w)])[0]
        ms = (time.perf_counter() - t0) * 1000
        top = int(np.argmax(probs))
        out.append((LABELS[top], float(probs[top]), ms, ""))
    return out


def run_predictions(models, conditions):
    clips = command_test_clips()
    clean = [load_clip(p) for p in tqdm(clips.audio_file, desc="Loading test clips")]
    rows = []
    for cond in conditions:
        waves = [noisy(w, CONDITIONS[cond], i) for i, w in enumerate(clean)]
        for name in models:
            preds = (predict_pretrained if name in PRETRAINED else predict_custom)(name, waves)
            for clip, (label, conf, ms, text) in zip(clips.itertuples(), preds):
                rows.append({"model": name, "type": "pretrained" if name in PRETRAINED else "custom",
                             "condition": cond, "sample_id": clip.sample_id,
                             "command_reference": clip.label, "command_prediction": label,
                             "confidence": round(conf, 4), "inference_time_ms": round(ms, 2),
                             "transcription": text, "locale": clip.locale, "gender": clip.gender,
                             "source": clip.source})
            print(f"  {cond:6s} {name:9s} accuracy "
                  f"{np.mean([r['command_prediction'] == r['command_reference'] for r in rows[-len(preds):]]):.1%}")
    return pd.DataFrame(rows)


def summarize(preds):
    out = []
    asr = pd.read_csv(RESULTS / "pretrained_results.csv") if (RESULTS / "pretrained_results.csv").exists() else None
    for name, g in preds.groupby("model", sort=False):
        row = {"model": name, "type": g.type.iloc[0]}
        for cond, c in g.groupby("condition"):
            acc = accuracy_score(c.command_reference, c.command_prediction)
            row[f"accuracy_{cond}_percent"] = round(100 * acc, 2)
            if cond == "clean":
                p, r, f, _ = precision_recall_fscore_support(c.command_reference, c.command_prediction,
                                                             labels=LABELS, average="macro", zero_division=0)
                row.update({"precision_macro_percent": round(100 * p, 2), "recall_macro_percent": round(100 * r, 2),
                            "f1_macro_percent": round(100 * f, 2),
                            "mean_inference_ms": round(c.inference_time_ms.mean(), 1),
                            "p95_inference_ms": round(c.inference_time_ms.quantile(0.95), 1)})
        if asr is not None and name in PRETRAINED:
            hit = asr[asr.model.str.startswith(f"{name} (")]
            if len(hit):
                row.update({"cv_wer_percent": hit.wer_percent.iloc[0], "cv_cer_percent": hit.cer_percent.iloc[0]})
        out.append(row)
    return pd.DataFrame(out)


def plots(preds, table):
    GRAPHS.mkdir(parents=True, exist_ok=True)
    order = [m for m in PRETRAINED + CUSTOM if m in set(table.model)]
    t = table.set_index("model").loc[order]
    colors = ["#4C72B0" if t.loc[m, "type"] == "pretrained" else "#DD8452" for m in order]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(order, t["accuracy_clean_percent"], color=colors)
    for i, v in enumerate(t["accuracy_clean_percent"]):
        ax.text(i, v + 1, f"{v:.1f}", ha="center")
    ax.set(ylim=(0, 105), ylabel="accuracy (%)", title="Command accuracy on unseen voices (blue = pretrained, orange = custom)")
    fig.tight_layout(); fig.savefig(GRAPHS / "compare_command_accuracy.png", dpi=130); plt.close(fig)

    conds = [c for c in CONDITIONS if f"accuracy_{c}_percent" in t]
    if len(conds) > 1:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for m in order:
            ax.plot(conds, [t.loc[m, f"accuracy_{c}_percent"] for c in conds], marker="o", label=m,
                    linestyle="-" if t.loc[m, "type"] == "pretrained" else "--")
        ax.set(ylabel="accuracy (%)", ylim=(0, 105), title="Robustness to background noise (white noise SNR)")
        ax.set_xticks(range(len(conds)), [{"clean": "clean", "snr10": "10 dB", "snr0": "0 dB"}[c] for c in conds])
        ax.legend(ncol=2); fig.tight_layout(); fig.savefig(GRAPHS / "compare_noise_robustness.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(order, t["mean_inference_ms"], color=colors)
    ax.set(yscale="log", ylabel="ms per clip (log scale)", title="Mean inference time per command")
    for i, v in enumerate(t["mean_inference_ms"]):
        ax.text(i, v * 1.1, f"{v:.0f}", ha="center")
    fig.tight_layout(); fig.savefig(GRAPHS / "compare_latency.png", dpi=130); plt.close(fig)

    if "cv_wer_percent" in t:
        a = t.dropna(subset=["cv_wer_percent"])
        x = np.arange(len(a))
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(x - 0.2, a.cv_wer_percent, 0.4, label="WER"); ax.bar(x + 0.2, a.cv_cer_percent, 0.4, label="CER")
        ax.set_xticks(x, a.index); ax.set(ylabel="%", title="Pretrained ASR on Common Voice test speakers")
        ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS / "compare_wer_cer.png", dpi=130); plt.close(fig)

    clean = preds[(preds.condition == "clean") & (preds.source == "tts")]
    by = clean.assign(ok=clean.command_reference == clean.command_prediction) \
              .pivot_table(index="model", columns="locale", values="ok", aggfunc="mean").loc[order] * 100
    by.round(1).to_csv(RESULTS / "accuracy_by_dialect.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(by.values, cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(by.columns)), by.columns, rotation=30); ax.set_yticks(range(len(by)), by.index)
    for i in range(by.shape[0]):
        for j in range(by.shape[1]):
            ax.text(j, i, f"{by.values[i, j]:.0f}", ha="center", va="center")
    ax.set_title("Command accuracy (%) by test voice / dialect"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(GRAPHS / "compare_accuracy_by_dialect.png", dpi=130); plt.close(fig)


CONF_BINS = [0, 0.6, 0.8, 0.95, 1.0001]


def calibration(preds):
    """Is a classifier's confidence honest? Per confidence band: clips, mean confidence, accuracy."""
    c = preds[(preds.condition == "clean") & (preds.type == "custom")].copy()
    c["band"] = pd.cut(c.confidence, CONF_BINS, right=False,
                       labels=["under 60%", "60-80%", "80-95%", "95-100%"])
    c["ok"] = c.command_reference == c.command_prediction
    t = c.groupby(["model", "band"], observed=True).agg(
        clips=("ok", "size"), mean_confidence_percent=("confidence", lambda x: 100 * x.mean()),
        accuracy_percent=("ok", lambda x: 100 * x.mean())).round(1).reset_index()
    t.to_csv(RESULTS / "confidence_calibration.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 100], [0, 100], "--", color="grey", label="perfectly honest")
    for m, g in t.groupby("model"):
        ax.plot(g.mean_confidence_percent, g.accuracy_percent, marker="o", label=m)
    ax.set(xlabel="stated confidence (%)", ylabel="actual accuracy (%)", xlim=(0, 102), ylim=(0, 102),
           title="Custom models: confidence vs. accuracy (clean test)")
    ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS / "compare_confidence.png", dpi=130); plt.close(fig)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=PRETRAINED + CUSTOM, choices=PRETRAINED + CUSTOM)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    new = run_predictions(a.models, a.conditions)
    path = RESULTS / "command_predictions.csv"
    if path.exists():
        old = pd.read_csv(path)
        keep = ~(old.model.isin(a.models) & old.condition.isin(a.conditions))
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(path, index=False, encoding="utf-8")
    table = summarize(new)
    table.to_csv(RESULTS / "final_evaluation.csv", index=False)
    plots(new, table)
    print(table.to_string(index=False))
    print(calibration(new).to_string(index=False))


if __name__ == "__main__":
    main()
