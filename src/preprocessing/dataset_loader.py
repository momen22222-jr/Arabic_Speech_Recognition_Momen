"""Load Arabic Common Voice from Hugging Face, and the processed manifest."""
from pathlib import Path
import pandas as pd

DATASET_ID = "MohamedRashad/common-voice-18-arabic"
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "processed" / "manifest.csv"

def load_arabic_dataset(dataset_id: str = DATASET_ID, split: str = "train"):
    from datasets import load_dataset  # heavy import, only needed for downloading
    print(f"Loading {dataset_id} (split={split}) ...")
    dataset = load_dataset(dataset_id, split=split)
    required = {"client_id", "sentence", "audio"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(
            f"Dataset schema changed. Missing columns: {sorted(missing)}. "
            f"Available columns: {dataset.column_names}"
        )
    return dataset

def load_manifest(split: str | None = None, manifest_path=MANIFEST) -> pd.DataFrame:
    """Read manifest.csv with audio_path/feature_path resolved to absolute paths
    on this machine. split: 'train', 'validation', 'test' or None for all rows."""
    df = pd.read_csv(manifest_path)
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    for col in ("audio_path", "feature_path"):
        df[col] = [str(ROOT / p) for p in df[col]]
    return df
