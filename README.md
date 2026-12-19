# Arabic Speech Recognition — Momen's Implementation

This package implements the dataset exploration, Arabic text normalization, audio preprocessing, feature extraction, speaker-aware data splitting, and ASR evaluation utilities.

## 1. Requirements
- macOS (Apple Silicon supported)
- Python **3.12**
- Internet connection for the first dataset download
- Recommended: at least 10–20 GB free space for a full corpus run (actual use depends on the dataset size)

## 2. Setup (run from this folder)
```bash
python3.12 -m venv venv312
source venv312/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `venv312` already exists, only run `source venv312/bin/activate`.

## 3. Verify packages
```bash
python -c "import numpy, pyarrow, datasets, dill; print(numpy.__version__, pyarrow.__version__, datasets.__version__, dill.__version__)"
python -c "from datasets import load_dataset; print('Hugging Face ready')"
```

## 4. Run the pipeline
Quick test (300 random recordings):
```bash
python -m src.preprocessing.prepare_dataset --max-samples 300
```
Full dataset:
```bash
python -m src.preprocessing.prepare_dataset
```
The first run downloads the dataset and may take time. The full run processes the entire training split and writes one WAV plus one compressed feature file per successful recording. Start with 300 before attempting the full run.

## 5. Outputs
- `data/processed/manifest.csv`: processed audio paths, normalized transcripts, speaker IDs, duration, split
- `data/processed/audio/*.wav`: mono 16 kHz peak-normalized audio
- `outputs/features/features.csv`: 208 fixed-size statistical features per recording
- `outputs/features/*.npz`: frame-level MFCC and log-Mel arrays
- `outputs/reports/dataset_metadata.csv`, `dataset_summary.json`, `preprocessing_report.json`, `split_summary.csv`, `failed_samples.csv`
- `outputs/graphs/*.png`: EDA and split plots

Features are 40 MFCC means + 40 MFCC standard deviations + 64 log-Mel means + 64 log-Mel standard deviations (208 values). The saved NPZ also retains frame-level MFCC and log-Mel matrices.

## 6. Evaluation
Create a CSV using this template:
```bash
python -m src.evaluation.make_template
```
Fill `data/processed/predictions_template.csv` with:
- `model` (e.g. whisper, wav2vec2, custom_cnn)
- `reference` (ground-truth transcript)
- `prediction` (model transcript)
- `inference_time_ms` (optional)
- `command_reference` and `command_prediction` (optional, for command classification)

Then run:
```bash
python -m src.evaluation.evaluation --input data/processed/predictions_template.csv
```
It reports WER, CER, exact-match rate, optional mean inference latency, and optional weighted command accuracy/precision/recall/F1. It can compare multiple models when the CSV has a `model` column.

## 7. Tests
```bash
pytest -q
```

## 8. Methodology and limitations
- Audio is converted to mono, resampled to 16 kHz, and peak-normalized.
- Arabic transcripts are normalized by removing diacritics/tatweel/punctuation and standardizing common Alef and Alef Maqsura variants.
- Speaker-aware GroupShuffleSplit targets approximately 80/10/10. Exact row proportions can vary because speakers are kept together. The script checks for speaker overlap.
- Missing speaker IDs are treated as unique rows, so speaker-level leakage cannot be ruled out for those rows.
- Common Voice is general read speech, **not** an audio-player command dataset. Use a separate labeled command dataset for command classification.
- MFCC/log-Mel statistical vectors are useful for classical ML baselines; neural ASR systems typically use frame-level features or raw audio.
- This archive contains code and setup instructions, not pre-downloaded dataset/audio or fabricated evaluation scores. Actual results are generated when you run it.

## 9. If installation fails
Ensure Python 3.12 is active (`python --version`), then:
```bash
python -m pip install --upgrade "numpy>=2.0,<3.0" "dill==0.3.8"
python -m pip install -r requirements.txt
```
