"""End-to-end Common Voice audit, preprocessing, features and speaker-safe splits.

Splits: train / validation / test = a speaker-grouped 80/10/10 of Common Voice's train split, plus
official_test = Common Voice's own test split (973 speakers, disjoint from all others), which the
pretrained models are scored on.
"""
import argparse, json, random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

from src.preprocessing.dataset_loader import load_arabic_dataset
from src.preprocessing.audio_preprocessing import load_and_preprocess_audio, save_wav
from src.preprocessing.text_preprocessing import normalize_arabic_text
from src.preprocessing.feature_extraction import extract_features, save_feature_arrays

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
GRAPHS, FEATURES, REPORTS = OUT/"graphs", OUT/"features", OUT/"reports"

def make_dirs():
    for p in [PROCESSED/"audio", GRAPHS, FEATURES, REPORTS]:
        p.mkdir(parents=True, exist_ok=True)

def create_eda(meta):
    meta.to_csv(REPORTS/"dataset_metadata.csv", index=False)
    stats = {
        "dataset_id": "MohamedRashad/common-voice-18-arabic",
        "rows_in_run": int(len(meta)),
        "unique_speakers": int(meta["client_id"].nunique(dropna=True)),
        "missing_speaker_ids": int(meta["client_id"].isna().sum()),
        "missing_transcripts": int(meta["sentence"].isna().sum()),
        "empty_transcripts": int(meta["sentence"].fillna("").astype(str).str.strip().eq("").sum()),
        "columns": list(meta.columns),
    }
    (REPORTS/"dataset_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    sns.set_theme(style="whitegrid")
    counts = meta["client_id"].value_counts().head(20)
    if len(counts):
        plt.figure(figsize=(12,5)); counts.plot(kind="bar")
        plt.title("Top 20 Speakers by Recording Count"); plt.ylabel("Recordings")
        plt.xticks(rotation=70, ha="right"); plt.tight_layout()
        plt.savefig(GRAPHS/"speaker_distribution.png", dpi=150); plt.close()
    lengths = meta["sentence"].fillna("").astype(str).str.split().str.len()
    plt.figure(figsize=(9,5)); sns.histplot(lengths, bins=30)
    plt.title("Transcript Length Distribution"); plt.xlabel("Words per transcript")
    plt.tight_layout(); plt.savefig(GRAPHS/"transcript_length_distribution.png", dpi=150); plt.close()
    return stats

def speaker_aware_split(frame, seed=42):
    frame = frame.reset_index(drop=True).copy()
    groups = frame["client_id"].fillna("").astype(str).to_numpy()
    for i, g in enumerate(groups):
        if not g: groups[i] = f"unknown_speaker_row_{i}"
    if len(set(groups)) < 3:
        raise ValueError("Need at least 3 speaker groups to create train/validation/test splits. Increase --max-samples.")
    train_idx, temp_idx = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=seed).split(frame, groups=groups))
    temp, temp_groups = frame.iloc[temp_idx].reset_index(drop=True), groups[temp_idx]
    val_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=seed+1).split(temp, groups=temp_groups))
    parts = [frame.iloc[train_idx].copy(), temp.iloc[val_idx].copy(), temp.iloc[test_idx].copy()]
    for part, name in zip(parts, ["train", "validation", "test"]): part["split"] = name
    speaker_sets = [set(p["client_id"].dropna().astype(str)) for p in parts]
    assert not (speaker_sets[0]&speaker_sets[1] or speaker_sets[0]&speaker_sets[2] or speaker_sets[1]&speaker_sets[2]), "Speaker leakage detected"
    return pd.concat(parts, ignore_index=True)

def preprocess_rows(ds, prefix):
    """Clean audio, normalised text and features for every row; returns (rows, feature_rows, failed)."""
    rows, feature_rows, failed = [], [], []
    for i, row in enumerate(tqdm(ds, desc=f"Preprocessing audio ({prefix})")):
        transcript = normalize_arabic_text(row.get("sentence", ""))
        audio_obj = row.get("audio")
        if not transcript or audio_obj is None:
            failed.append({"row_id": i, "reason": "missing transcript or audio"}); continue
        try:
            waveform, sr, duration = load_and_preprocess_audio(audio_obj)
            sample_id = f"{prefix}_{i:07d}"
            wav_path = save_wav(waveform, PROCESSED/"audio"/f"{sample_id}.wav", sr)
            feat, mfcc, mel = extract_features(waveform, sr)
            feat_path = save_feature_arrays(mfcc, mel, FEATURES/f"{sample_id}.npz")
            rows.append({
                # Paths relative to the project root so the manifest works on any machine.
                "sample_id": sample_id,
                "audio_path": Path(wav_path).relative_to(ROOT).as_posix(),
                "feature_path": Path(feat_path).relative_to(ROOT).as_posix(),
                "transcript": transcript, "client_id": row.get("client_id"),
                "duration_seconds": duration, "sample_rate": sr, "num_samples": len(waveform),
                "up_votes": row.get("up_votes"), "down_votes": row.get("down_votes"),
                "age": row.get("age"), "gender": row.get("gender"), "accent": row.get("accent")
            })
            feature_rows.append({"sample_id": sample_id, **feat})
        except Exception as e:
            failed.append({"row_id": i, "reason": repr(e)})
    return rows, feature_rows, failed

def write_split_summary(manifest):
    summary = manifest.groupby("split").agg(
        recordings=("sample_id","count"), speakers=("client_id","nunique"),
        total_hours=("duration_seconds", lambda x: round(x.sum()/3600, 3)),
        mean_duration_seconds=("duration_seconds","mean")).reset_index()
    summary.to_csv(REPORTS/"split_summary.csv", index=False)
    return summary

def add_official_test(max_per_speaker=3, seed=42):
    """Common Voice's own test split as split 'official_test': 973 speakers, none of them in
    its train split (our train/validation/test come only from 23 train-split speakers).
    Up to max_per_speaker clips each, so every voice counts about equally."""
    make_dirs()
    ds = load_arabic_dataset(split="test")
    ids = pd.Series(ds["client_id"])
    keep = ids.sample(frac=1, random_state=seed).groupby(ids).head(max_per_speaker).index
    ds = ds.select(sorted(keep))
    rows, feature_rows, failed = preprocess_rows(ds, "cv_test")
    new = pd.DataFrame(rows).assign(split="official_test")
    manifest = pd.read_csv(PROCESSED/"manifest.csv")
    manifest = manifest[manifest.split != "official_test"]
    assert not set(new.client_id) & set(manifest.client_id), "Speaker leakage detected"
    manifest = pd.concat([manifest, new], ignore_index=True)
    manifest.to_csv(PROCESSED/"manifest.csv", index=False)
    feats = pd.read_csv(FEATURES/"features.csv")
    feats = feats[~feats.sample_id.str.startswith("cv_test_")]
    pd.concat([feats, pd.DataFrame(feature_rows)], ignore_index=True).to_csv(FEATURES/"features.csv", index=False)
    pd.DataFrame(failed).to_csv(REPORTS/"failed_official_test.csv", index=False)
    summary = write_split_summary(manifest)
    report = json.loads((REPORTS/"preprocessing_report.json").read_text(encoding="utf-8"))
    report["official_test"] = {"rows_selected": int(len(ds)), "successfully_processed": len(new),
                               "speakers": int(new.client_id.nunique()), "max_clips_per_speaker": max_per_speaker,
                               "note": "Common Voice 18 test split; speakers disjoint from every other split"}
    (REPORTS/"preprocessing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))

def run_pipeline(max_samples=None, seed=42):
    make_dirs()
    ds = load_arabic_dataset()
    if max_samples:
        n = min(int(max_samples), len(ds))
        ds = ds.select(sorted(random.Random(seed).sample(range(len(ds)), n)))
    # Remove audio before pandas conversion to avoid decoding the entire corpus.
    meta = ds.remove_columns(["audio"]).to_pandas()
    stats = create_eda(meta)
    print("\nDataset overview:\n", json.dumps(stats, ensure_ascii=False, indent=2))
    rows, feature_rows, failed = preprocess_rows(ds, "cv_ar")
    if len(rows) < 3:
        pd.DataFrame(failed).to_csv(REPORTS/"failed_samples.csv", index=False)
        raise RuntimeError(f"Only {len(rows)} audio rows processed. See {REPORTS/'failed_samples.csv'}")
    manifest = speaker_aware_split(pd.DataFrame(rows), seed)
    manifest.to_csv(PROCESSED/"manifest.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(FEATURES/"features.csv", index=False)
    pd.DataFrame(failed).to_csv(REPORTS/"failed_samples.csv", index=False)
    summary = write_split_summary(manifest)
    plt.figure(figsize=(8,5)); sns.barplot(data=summary, x="split", y="recordings")
    plt.title("Speaker-aware Train / Validation / Test Split"); plt.tight_layout()
    plt.savefig(GRAPHS/"split_distribution.png", dpi=150); plt.close()
    plt.figure(figsize=(9,5)); sns.histplot(manifest["duration_seconds"], bins=35)
    plt.title("Processed Audio Duration Distribution"); plt.xlabel("Seconds"); plt.tight_layout()
    plt.savefig(GRAPHS/"audio_duration_distribution.png", dpi=150); plt.close()
    report = {
        "dataset_id": "MohamedRashad/common-voice-18-arabic",
        "rows_selected": int(len(ds)), "successfully_processed": int(len(manifest)),
        "failed_rows": int(len(failed)), "sample_rate_hz": 16000, "channels": 1,
        "feature_dimensions": int(len(feature_rows[0])-1),
        "features": "40 MFCC means + 40 MFCC stds + 64 log-Mel means + 64 log-Mel stds",
        "speaker_leakage_check": "passed",
        "split_counts": {r["split"]: int(r["recordings"]) for _,r in summary.iterrows()},
        "split_note": "Group-based split approximates 80/10/10; speaker integrity takes priority over exact percentages."
    }
    (REPORTS/"preprocessing_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPIPELINE COMPLETED\n", json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Manifest: {PROCESSED/'manifest.csv'}")
    print(f"Features: {FEATURES/'features.csv'}")
    print(f"Reports: {REPORTS}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=None, help="Limit rows for a quick smoke test; omit for full split.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--official-test-only", action="store_true",
                    help="Only (re)add Common Voice's official test split to an existing manifest.")
    args = ap.parse_args()
    if not args.official_test_only:
        run_pipeline(args.max_samples, args.seed)
    if args.max_samples is None:
        add_official_test(seed=args.seed)
