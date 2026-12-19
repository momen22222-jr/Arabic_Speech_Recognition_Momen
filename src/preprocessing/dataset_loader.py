"""Load Arabic Common Voice from Hugging Face."""
from datasets import load_dataset

DATASET_ID = "MohamedRashad/common-voice-18-arabic"

def load_arabic_dataset(dataset_id: str = DATASET_ID, split: str = "train"):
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
