# Custom Arabic voice-command classifiers (Moaz)

Code: `src/custom_models/`. The four models are **command classifiers**, not open transcription
systems: they map a short recording to one of 7 classes:

| Class | Example phrases (training vocabulary in `app/command_detector.py`) |
|---|---|
| PLAY | شغل، شغل الأغنية، تشغيل، شغل الموسيقى، ابدأ التشغيل |
| PAUSE | وقف، إيقاف مؤقت، وقف الأغنية، إيقاف الموسيقى، استنى |
| NEXT | التالي، الأغنية التالية، اللي بعدها، الأغنية اللي بعدها، بعدها |
| PREVIOUS | السابق، الأغنية السابقة، اللي قبلها، الأغنية اللي قبلها، ارجع |
| VOLUME_UP | ارفع الصوت، علي الصوت، زود الصوت، صوت أعلى |
| VOLUME_DOWN | اخفض الصوت، وطي الصوت، قلل الصوت، صوت أقل |
| UNKNOWN | anything else: other sentences, Common Voice speech |

```python
from src.custom_models.custom_models import load_custom_model
p = load_custom_model("cnn").predict_audio("clip.wav")       # or (samples, sample_rate=48000)
p.command        # "NEXT", or None for UNKNOWN / confidence below 0.6
p.confidence, p.inference_time_ms
```

## Dataset (`generate_command_dataset.py`)
Common Voice contains no spoken commands, so command audio is synthesised with Microsoft's neural
Arabic voices through `edge-tts` (needs internet): 32 voices from 16 countries (one female and
one male each), every phrase at 3 rate/pitch settings (normal; −15 % rate −8 Hz; +15 % rate +8 Hz).
The UNKNOWN class combines 10 non-command sentences per voice (so "synthetic voice" can't be used
as a shortcut for "command") and Momen's Common Voice clips.

Split by voice (speaker separation): **test** = 6 voices never seen in training (Egypt M, Saudi
Arabia F, Morocco M, Lebanon F, Iraq M, UAE F); **validation** = 5 voices; **train** = 21 voices.
Common Voice clips keep Momen's speaker-separated split. The audio (`data/commands/audio/`) is
git-ignored; re-run the script to recreate it. The manifest is committed.

Limitation: TTS voices are cleaner and more uniform than real people, so the accuracy on the
test voices is an upper bound for real microphones. Training augmentation (below) and the noise
tests in the final evaluation partly address this.

## Features (`feature_extraction.py`)
All audio: Momen's preprocessing (mono, 16 kHz, peak-normalised), then leading/trailing silence
trimmed (15 dB below peak; 30 dB left room noise in microphone clips). Framing as in Momen's features: 1024-sample FFT, 256-sample hop (16 ms).

| Model | Feature | Shape |
|---|---|---|
| SVM | Momen's statistics: 40 MFCC mean + std, 64 log-Mel mean + std | 208 |
| HMM, LSTM | 13 MFCC + Δ + ΔΔ, normalised per utterance (CMVN) | frames × 39 |
| CNN | log-Mel spectrogram, normalised, padded/cropped to 2.56 s | 64 × 160 |

Training-only augmentation (each training clip gets 2 extra copies): speed 0.88–1.12×, gain
0.5–1.0, white noise at 5–30 dB SNR (70 % of copies), up to 0.2 s of silence added on each side.

## Architectures

### SVM (`svm_model.py`)
```mermaid
flowchart LR
  A[208 statistics] --> B[StandardScaler] --> C[SVC] --> D[CalibratedClassifierCV<br/>class probabilities]
```
Grid searched on validation accuracy: linear kernel C ∈ {0.01, 0.1, 1, 10}; RBF kernel
C ∈ {1, 10, 100} × γ ∈ {scale, 0.001, 0.01}. The best configuration is refit with probability
calibration (3-fold).

### HMM (`hmm_model.py`)
```mermaid
flowchart LR
  A[MFCC+Δ+ΔΔ frames] --> H1[GaussianHMM PLAY]
  A --> H2[GaussianHMM PAUSE]
  A --> H3[...]
  A --> H7[GaussianHMM UNKNOWN]
  H1 & H2 & H3 & H7 --> S[log-likelihood per frame] --> M[argmax / softmax]
```
One HMM per class with diagonal-covariance Gaussian emissions. The hidden states stand for the
successive sound segments of a phrase, the transition matrix for how they follow each other, and
the emission Gaussians for what each segment sounds like. Trained with Baum–Welch (25 iterations).
The number of states (3, 5 or 8) is chosen on validation accuracy. Prediction: the class whose HMM
gives the highest log-likelihood; confidence is a softmax over per-frame log-likelihoods.

### CNN (`cnn_model.py`)
```mermaid
flowchart LR
  A["log-Mel 1×64×160"] --> B["Conv3×3 16 · BN · ReLU · MaxPool"] --> C["Conv3×3 32 · BN · ReLU · MaxPool"]
  C --> D["Conv3×3 64 · BN · ReLU · MaxPool"] --> E["Conv3×3 128 · BN · ReLU"] --> F[Global avg pool]
  F --> G["Dropout 0.3 · Linear 128→64 · ReLU"] --> H["Dropout 0.3 · Linear 64→7"] --> I[softmax]
```
About 100k parameters. Training uses SpecAugment-style masking (one random band of up to 8 Mel
bins and up to 20 frames zeroed per clip).

### LSTM (`lstm_model.py`)
```mermaid
flowchart LR
  A["MFCC+Δ+ΔΔ frames×39"] --> B["packed sequence"] --> C["BiLSTM 2 layers · 128 per direction · dropout 0.3"]
  C --> D["mean + max over real frames (512)"] --> E["Dropout 0.3 · Linear 512→7"] --> F[softmax]
```
Padded frames are packed away so they never reach the LSTM or the pooling.

### Training (CNN and LSTM, `torch_classifier.py`)
Cross-entropy loss, Adam (lr 1e-3, weight decay 1e-4), batch 32, up to 40 epochs. Train and
validation loss/accuracy are recorded every epoch; the weights with the lowest validation loss are
kept, and training stops after 8 epochs without improvement (overfitting guard). Curves:
`outputs/graphs/training_cnn.png`, `training_lstm.png`.

## Running
```powershell
python -m src.custom_models.generate_command_dataset   # ~3,000 clips, resumable
python -m src.custom_models.train_custom_models        # trains + tests all four
```
Outputs: `models_saved/{svm,hmm}.joblib`, `models_saved/{cnn,lstm}.pt`,
`outputs/results/custom_results.csv`, `custom_predictions.csv`, `outputs/graphs/training_*.png`,
`confusion_*.png`, and `outputs/reports/custom_training.json` (search logs, chosen
hyperparameters, epochs, parameter counts).

Tests: `tests/test_custom_models.py` trains every model on synthetic tone "commands" (no dataset
needed), checks save/load round-trips, and, once trained, checks the real weights on the unseen
test voices.
