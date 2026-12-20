# Arabic Speech Recognition

Arabic speech recognition with 8 models, compared on the same data and usable live from a desktop
app: 4 pretrained ASR models transcribe Arabic speech (Whisper, Wav2Vec 2.0, HuBERT, XLS-R) and
4 custom models classify spoken commands (SVM, HMM, CNN, LSTM; e.g. «شغل», «التالي», «ارفع الصوت»).

| Part | Owner | Code | Docs |
|---|---|---|---|
| Dataset, preprocessing, splitting, evaluation | Momen | `src/preprocessing/`, `src/evaluation/` | this README, sections 1–9 |
| Pretrained ASR: Whisper, Wav2Vec 2.0, HuBERT, XLS-R | Abdelaziz | `src/models/` | [docs/pretrained_models.md](docs/pretrained_models.md) |
| Custom command classifiers: SVM, HMM, CNN, LSTM | Moaz | `src/custom_models/`, `models_saved/` | [docs/custom_models.md](docs/custom_models.md) |
| GUI, microphone, command detection, integration, real-time testing | Reem | `app/`, `main.py` | [app/README.md](app/README.md) |
| Final comparison of all models | Momen | `src/evaluation/compare_models.py` | [docs/final_evaluation_report.md](docs/final_evaluation_report.md) |

### Quick start (Windows, from this folder)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r app\requirements.txt
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126   # or CPU build
pip install -r requirements-models.txt
python main.py           # the app (each model loads when first selected)
python main.py --preload # for a presentation: loads all 8 models first (~30 s), then switching is immediate
```
Full pipeline, in order (each step writes what the next one reads):
```powershell
python -m src.preprocessing.prepare_dataset --max-samples 300   # Momen: Common Voice subset
python -m src.models.run_pretrained_eval                         # Abdelaziz: WER/CER
python -m src.custom_models.generate_command_dataset             # Moaz: TTS command data
python -m src.custom_models.train_custom_models                  # Moaz: train + test
python -m src.evaluation.compare_models                          # Momen: all 8 models
pytest -q
```

---

The sections below document Momen's part: dataset exploration, Arabic text normalization, audio preprocessing, feature extraction, speaker-aware data splitting, and ASR evaluation utilities.

## 1. Requirements
- macOS (Apple Silicon supported) or Windows
- Python **3.12** (3.13+ is not supported by the pinned `datasets`/`dill` versions)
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

On Windows (PowerShell):
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Then run the commands below the same way. `run_quick_test.sh` is macOS/Linux only; on Windows run its two commands directly.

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
The first run downloads the dataset and may take time. The full run processes the entire training split (28,410 clips, about 10 minutes after a 2.7 GB download) plus Common Voice's official test split, and writes one WAV plus one compressed feature file per successful recording. Start with 300 before attempting the full run.

## 5. Outputs
- `data/processed/manifest.csv`: processed audio paths (relative to the project root), normalized transcripts, speaker IDs, duration, split. Load it with `from src.preprocessing.dataset_loader import load_manifest; load_manifest("test")` to get absolute paths for the current machine.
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
- Common Voice puts its few prolific speakers in its train split: all 28,410 clips there come from **23 speakers**, so our test split holds only 3 voices (22,182 / 1,672 / 4,556 clips; 18 / 2 / 3 speakers). The full run therefore also adds `official_test`: Common Voice's own test split, **973 speakers** who appear in no other split, at most 3 clips each. The pretrained models are scored on `official_test` (`run_pretrained_eval --split test` scores Momen's split instead), and the command test set takes its non-command speech from it. `python -m src.preprocessing.prepare_dataset --official-test-only` adds it to an existing manifest.
- Missing speaker IDs are treated as unique rows, so speaker-level leakage cannot be ruled out for those rows.
- Common Voice is general read speech, **not** a voice-command dataset. The command classifiers use a separate labelled command set (see [docs/custom_models.md](docs/custom_models.md)).
- MFCC/log-Mel statistical vectors are useful for classical ML baselines; neural ASR systems typically use frame-level features or raw audio.
- This archive contains code and setup instructions, not pre-downloaded dataset/audio or fabricated evaluation scores. Actual results are generated when you run it.

## 9. If installation fails
Ensure Python 3.12 is active (`python --version`), then:
```bash
python -m pip install --upgrade "numpy>=2.0,<3.0" "dill==0.3.8"
python -m pip install -r requirements.txt
```
