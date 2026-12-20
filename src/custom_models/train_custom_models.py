"""Train and test the custom command classifiers (SVM, HMM, CNN, LSTM).

    python -m src.custom_models.train_custom_models                 # all four
    python -m src.custom_models.train_custom_models --models cnn lstm

Uses data/commands/commands_manifest.csv (voice-separated train/validation/test). The training
split gets 2 extra augmented copies of every clip (speed, gain, noise, padding); validation is
used for hyperparameters and early stopping; the test split is only touched at the end.
Outputs: models_saved/*, outputs/results/custom_results.csv, custom_predictions.csv,
outputs/graphs/training_*.png, outputs/reports/custom_training.json
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tqdm import tqdm

from src.custom_models.base import LABELS, UNKNOWN
from src.custom_models.custom_models import CUSTOM_MODELS, MODELS_DIR, model_class, weights_path
from src.custom_models.feature_extraction import FEATURE_FUNCS, augment, load_clip
from src.preprocessing.dataset_loader import ROOT

MANIFEST = ROOT / "data" / "commands" / "commands_manifest.csv"
RESULTS, GRAPHS, REPORTS = ROOT / "outputs" / "results", ROOT / "outputs" / "graphs", ROOT / "outputs" / "reports"
N_AUGMENT = 2


def load_command_manifest(split=None) -> pd.DataFrame:
    df = pd.read_csv(MANIFEST)
    if split:
        df = df[df.split == split].reset_index(drop=True)
    df["audio_file"] = [str(ROOT / p) for p in df.audio_path]
    return df


def load_waves(df, desc):
    return [load_clip(p) for p in tqdm(df.audio_file, desc=desc)]


def build_training_set(train_df, seed=0):
    rng = np.random.default_rng(seed)
    waves = load_waves(train_df, "Loading train")
    labels = list(train_df.label)
    aug_waves, aug_labels = list(waves), list(labels)
    for _ in range(N_AUGMENT):
        aug_waves += [augment(w, rng) for w in tqdm(waves, desc="Augmenting")]
        aug_labels += labels
    return aug_waves, aug_labels


def featurize(waves, feature):
    return [FEATURE_FUNCS[feature](w) for w in tqdm(waves, desc=f"Features: {feature}", leave=False)]


def plot_history(name, history):
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="validation")
    ax[0].set(title=f"{name.upper()} loss", xlabel="epoch", ylabel="cross-entropy"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_accuracy, label="train"); ax[1].plot(h.epoch, h.val_accuracy, label="validation")
    ax[1].set(title=f"{name.upper()} accuracy", xlabel="epoch", ylim=(0, 1.02)); ax[1].legend()
    fig.tight_layout(); fig.savefig(GRAPHS / f"training_{name}.png", dpi=130); plt.close(fig)


def plot_confusion(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right"); ax.set_yticks(range(len(LABELS)), LABELS)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(title=f"{name.upper()} confusion matrix (test)", xlabel="predicted", ylabel="true")
    fig.tight_layout(); fig.savefig(GRAPHS / f"confusion_{name}.png", dpi=130); plt.close(fig)


def evaluate(name, model, test_df, test_waves):
    rows = []
    for r, w in zip(test_df.itertuples(), test_waves):
        t0 = time.perf_counter()
        probs = model.predict_proba([FEATURE_FUNCS[model.feature](w)])[0]
        ms = (time.perf_counter() - t0) * 1000
        top = int(np.argmax(probs))
        rows.append({"model": name, "sample_id": r.sample_id, "command_reference": r.label,
                     "command_prediction": LABELS[top], "confidence": round(float(probs[top]), 4),
                     "inference_time_ms": round(ms, 2), "locale": r.locale, "gender": r.gender,
                     "source": r.source})
    preds = pd.DataFrame(rows)
    p, rc, f, _ = precision_recall_fscore_support(preds.command_reference, preds.command_prediction,
                                                  labels=LABELS, average="macro", zero_division=0)
    summary = {"model": name, "samples": len(preds),
               "accuracy_percent": round(100 * accuracy_score(preds.command_reference, preds.command_prediction), 2),
               "precision_macro_percent": round(100 * p, 2), "recall_macro_percent": round(100 * rc, 2),
               "f1_macro_percent": round(100 * f, 2),
               "mean_inference_ms": round(preds.inference_time_ms.mean(), 2)}
    plot_confusion(name, preds.command_reference, preds.command_prediction)
    return preds, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(CUSTOM_MODELS), choices=list(CUSTOM_MODELS))
    a = ap.parse_args()
    for d in (MODELS_DIR, RESULTS, GRAPHS, REPORTS):
        d.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = (load_command_manifest(s) for s in ("train", "validation", "test"))
    print(pd.DataFrame({s: d.label.value_counts() for s, d in
                        [("train", train_df), ("validation", val_df), ("test", test_df)]}))
    train_waves, train_labels = build_training_set(train_df)
    val_waves, test_waves = load_waves(val_df, "Loading validation"), load_waves(test_df, "Loading test")

    feats = {}
    all_preds, summaries, report = [], [], {}
    for name in a.models:
        cls = model_class(name)
        if cls.feature not in feats:
            feats[cls.feature] = (featurize(train_waves, cls.feature), featurize(val_waves, cls.feature))
        Xtr, Xva = feats[cls.feature]
        print(f"\n=== Training {name} on {len(Xtr)} examples ({cls.feature})")
        t0 = time.perf_counter()
        model = cls().fit(Xtr, train_labels, Xva, list(val_df.label))
        train_s = time.perf_counter() - t0
        model.save(weights_path(name))
        if getattr(model, "history", None):
            plot_history(name, model.history)
        preds, summary = evaluate(name, model, test_df, test_waves)
        summary["train_time_s"] = round(train_s, 1)
        print(json.dumps(summary, indent=2))
        all_preds.append(preds); summaries.append(summary)
        report[name] = {"train_time_s": train_s, "search_log": getattr(model, "search_log", None),
                        "chosen": getattr(model, "params", None) or getattr(model, "n_states", None) or model.hparams,
                        "epochs": len(getattr(model, "history", []) or []),
                        "parameters": sum(p.numel() for p in model.net.parameters()) if hasattr(model, "net") else None}

    def merge(path, new):
        if path.exists():
            old = pd.read_csv(path)
            new = pd.concat([old[~old.model.isin(a.models)], new], ignore_index=True)
        new.to_csv(path, index=False, encoding="utf-8")
        return new

    merge(RESULTS / "custom_predictions.csv", pd.concat(all_preds, ignore_index=True))
    results = merge(RESULTS / "custom_results.csv", pd.DataFrame(summaries))
    old = json.loads((REPORTS / "custom_training.json").read_text()) if (REPORTS / "custom_training.json").exists() else {}
    (REPORTS / "custom_training.json").write_text(json.dumps({**old, **report}, indent=2, default=str))
    print("\n", results.to_string(index=False))


if __name__ == "__main__":
    main()
