# Pretrained Arabic speech recognition models (Abdelaziz)

Code: `src/models/`. One interface for all four:

```python
from src.models.pretrained_models import load_model, available_models
r = load_model("whisper").transcribe("clip.wav")                 # file path, or
r = load_model("xlsr").transcribe(samples, sample_rate=48000)    # numpy array from a microphone
r.text, r.inference_time_ms, r.audio_duration_s
```

Every input goes through Momen's preprocessing (`load_and_preprocess_audio`: mono, 16 kHz,
peak-normalised). Errors are typed: `UnsupportedAudioError` (missing file, unsupported extension,
unreadable audio, numpy array without a sample rate) and `ModelLoadError` (unknown model name,
download failure, or a checkpoint that cannot actually transcribe Arabic).

## Installation

```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU
pip install -r requirements-models.txt
```
Checkpoints download from Hugging Face on first use (~1–2.5 GB each) into the project's
`.hf_cache/` folder (git-ignored; set `HF_HOME` to put them elsewhere). All four run on CPU too,
just slower. On a GPU the CTC models run in float16 (one that overflows, as HuBERT-large does,
switches itself to float32 on its first clip); Whisper always runs in float32, because in float16
it outputs only "!!!!" on Turing GPUs such as the T1200. One model needs under 2 GB of GPU memory;
`unload_all()` frees it before the next one loads (the app does this when you switch models).

## The four models

| Slot | Checkpoint | Architecture | Pretraining | Fine-tuned on | Size |
|---|---|---|---|---|---|
| Whisper | `openai/whisper-small` | Transformer encoder–decoder, log-Mel input, generates text tokens | 680k h weakly supervised, 97 languages | (same; multitask) | 244M |
| Wav2Vec 2.0 | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` | CNN feature encoder + 24-layer Transformer + linear CTC head | XLSR-53: 56k h, 53 languages | Common Voice 6.1 ar + Arabic Speech Corpus | 315M |
| HuBERT | `jonatasgrosman/exp_w2v2t_ar_hubert_s290` | Same layout as wav2vec 2.0, but pretrained by predicting k-means cluster targets | hubert-large-ll60k: 60k h English (LibriLight) | Common Voice 7.0 ar | 315M |
| XLS-R | `AndrewMcDowell/wav2vec2-xls-r-300m-arabic` | wav2vec 2.0 layout | XLS-R: 436k h, 128 languages | Common Voice 7.0 ar | 300M |

**Whisper** (`whisper_model.py`) is forced to `language="ar", task="transcribe"`. Its input
window is 30 s, so longer audio is cut into 30 s chunks. Sizes: tiny, base, small (default),
medium and `openai/whisper-large-v3-turbo` (the last two only just fit a 4 GB GPU in float32).
Pass `checkpoint=` to switch. Whisper writes digits as numerals and adds punctuation;
Momen's normaliser removes the punctuation before WER/CER.

**Wav2Vec 2.0, HuBERT, XLS-R** (`wav2vec_model.py`, `hubert_model.py`, `xlsr_model.py`) share one
CTC implementation: the encoder outputs a probability for every character every 20 ms, the most
likely character per frame is taken (greedy decoding), repeats and blanks are collapsed, and `|`
becomes a space. No language model is used, so spelling errors show up directly in CER.

### Checkpoint verification
Loading weights is not the same as being able to transcribe. Before use, every CTC checkpoint is
checked for:
1. a `*ForCTC` architecture (a transcription head was actually trained),
2. the expected model type for its slot (`hubert` for HuBERT, `wav2vec2` for the others),
3. a tokenizer that contains the Arabic alphabet,
4. tokenizer ids that fit inside the CTC head's output size.

Rejected candidates and why:
- `asafaya/hubert-large-arabic-transcribe`: despite the name it is a bare `HubertModel` with no
  transcription head and no tokenizer (and no weights file on the Hub).
- `infinitejoy/wav2vec2-large-xls-r-300m-arabic`: has a CTC head but no `vocab.json`, so its
  outputs cannot be turned into text.

**HuBERT word splitting.** This checkpoint often inserts word boundaries inside words
(«بل نحن محرومون» → «ب ال ن ح ن م ح ر م ون»). That is the checkpoint, not the decoding: the
author's own Common Voice 7 test transcriptions in the model repo show the same pattern. It is an
experimental fine-tune and the only Arabic HuBERT with a CTC head on the Hub, so its WER is very
high while its CER (which counts the extra spaces too) is far better.

Alternative: `omarxadel/hubert-large-arabic-egyptian` (HuBERT, Egyptian Arabic from MGB-3 and an
Egyptian conversational corpus) can be used with `load_model("hubert", checkpoint=...)`.

## Evaluation

```powershell
python -m src.models.run_pretrained_eval            # all four on Momen's Common Voice test split
python -m src.models.run_pretrained_eval --models whisper --checkpoint openai/whisper-large-v3-turbo
```
Writes `outputs/results/pretrained_predictions.csv` (one row per clip, in the column format of
Momen's `evaluate_csv`) and `outputs/results/pretrained_results.csv` (WER, CER, exact match,
mean/median inference time, real-time factor, load time). Timing excludes file loading and
includes feature extraction, the model, and decoding; GPU work is synchronised before the clock
stops, and the first clip is a warm-up that is not counted.

**Caveat: possible test-set overlap.** The three CTC checkpoints were fine-tuned on Common Voice
6.1/7.0 Arabic. Momen's test split comes from the Common Voice 18 *train* split, which contains
the older releases' recordings, and Common Voice reuses sentences across speakers. Some test clips
or sentences may have been seen in fine-tuning, so their WER here is likely optimistic compared
with new speech. The Wav2Vec 2.0 checkpoint's 4.4 % WER here, against 39.6 % on its own published
Common Voice test set, strongly suggests exactly that. Whisper's training data is not published. The command-recognition evaluation
(`docs/final_evaluation_report.md`) uses audio none of the models has seen.

## Tests
`tests/test_pretrained_models.py`: fast tests (registry, typed audio errors, resampling, and the
checkpoint verification rules on tiny locally-built models) always run. Tests that download and
run the four real models run with `$env:RUN_MODEL_TESTS = "1"; pytest tests/test_pretrained_models.py`.
