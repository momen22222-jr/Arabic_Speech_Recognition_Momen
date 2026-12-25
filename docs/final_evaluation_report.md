# Final evaluation report

All numbers come from files written by the scripts, except the small live-microphone check in
section 3. Re-run with
`python -m src.models.run_pretrained_eval`, `python -m src.custom_models.train_custom_models`,
`python -m src.evaluation.compare_models`, then open `notebooks/model_comparison.ipynb`.
Hardware: laptop, NVIDIA T1200 (4 GB), Windows 11, Python 3.12, PyTorch 2.14 (CUDA 12.6).

## 1. Arabic transcription (pretrained models)

Common Voice 18's official test split: 2,451 clips from 973 speakers who appear in no other split,
at most 3 clips each. Source: `outputs/results/pretrained_results.csv`.

| Model | Checkpoint | WER % | CER % | Exact match % | ms / clip | Real-time factor |
|---|---|---:|---:|---:|---:|---:|
| Wav2Vec 2.0 | jonatasgrosman/wav2vec2-large-xlsr-53-arabic | **26.14** | **7.91** | **37.9** | 131 | 0.030 |
| XLS-R | AndrewMcDowell/wav2vec2-xls-r-300m-arabic | 33.58 | 9.66 | 26.0 | 132 | 0.030 |
| Whisper | openai/whisper-small | 44.51 | 18.12 | 18.5 | 1235 | 0.283 |
| HuBERT | jonatasgrosman/exp_w2v2t_ar_hubert_s290 | 111.07 | 25.13 | 7.2 | 133 | 0.030 |

![WER/CER](../outputs/graphs/compare_wer_cer.png)

**Read with care:**
- **These numbers replace an earlier, easier test.** The first version of this report used 55 clips
  from 3 speakers, taken from Common Voice's *train* split, and gave Wav2Vec 2.0 a WER of 4.42 %.
  That checkpoint was fine-tuned on Common Voice 6.1, whose recordings are part of that split, so it
  had probably heard some of the clips. The official test split avoids this and has far more voices.
- **Some overlap is still possible.** Wav2Vec 2.0, XLS-R and HuBERT were fine-tuned on older Common
  Voice releases, and Common Voice reuses sentences across speakers.
- **HuBERT's WER above 100 % is the checkpoint, not the code.** It inserts spaces inside words
  («وصلت البارحة» → «و ص ل ت ال ب ار حى»), and every split adds word errors: it writes 1.44 words for
  each real one. The model author's own transcriptions in the model repo show the same behaviour.
  Its CER (25.13 %) is the fairer view.

## 2. Voice-command recognition (all 8 models)

Test set: 654 clips. 504 are commands spoken by 6 TTS voices that no custom model was trained on
(Egypt, Saudi Arabia, Morocco, Lebanon, Iraq, UAE), and 150 are "UNKNOWN": 60 non-command clips from
those voices plus 90 clips of real speech from Common Voice's official test speakers. Pretrained
models transcribe and then use `app/command_detector.py`; custom models classify directly.
Source: `outputs/results/final_evaluation.csv`.

| Model | Type | Accuracy % | Precision % | Recall % | F1 % | ms / command | Accuracy at 10 dB SNR | Accuracy at 0 dB SNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LSTM** | custom | **99.85** | **99.84** | **99.90** | **99.87** | 30 | **98.32** | **81.65** |
| CNN | custom | 97.55 | 97.40 | 97.89 | 97.62 | **8** | 85.93 | 65.44 |
| SVM | custom | 94.04 | 94.61 | 93.33 | 93.87 | 11 | 32.72 | 20.49 |
| Wav2Vec 2.0 | pretrained | 90.06 | 94.21 | 89.75 | 91.44 | 38 | 78.75 | 44.34 |
| XLS-R | pretrained | 85.47 | 93.05 | 85.11 | 87.79 | 35 | 79.05 | 51.99 |
| Whisper | pretrained | 77.98 | 90.91 | 74.62 | 78.85 | 390 | 57.19 | 40.52 |
| HMM | custom | 74.16 | 80.76 | 73.06 | 74.88 | 9 | 60.40 | 49.24 |
| HuBERT | pretrained | 65.44 | 89.52 | 61.95 | 69.07 | 35 | 37.31 | 24.01 |

Precision, recall and F1 are macro averages over the 7 classes, on clean audio. Time is per clip,
for features plus model (plus decoding for pretrained models), GPU synchronised. In the app, the
measured response time also includes saving the recording and updating the window.

- **Silence trimming:** the SVM, CNN and LSTM were retrained with silence trimmed at 15 dB below
  peak. The HMM was not: it was trained at 30 dB and is tested here on audio trimmed at 15 dB.
- **Confidence threshold:** custom models are scored here on their top class. The app also rejects
  custom-model answers below 60 % confidence. That hardly affects the LSTM (5 of 654 clips), but the
  HMM is below 60 % on 429 clips, so in the app it often answers "not understood"
  (`outputs/results/confidence_calibration.csv`).

![accuracy](../outputs/graphs/compare_command_accuracy.png)
![noise](../outputs/graphs/compare_noise_robustness.png)
![latency](../outputs/graphs/compare_latency.png)

### Which model is best?
- **For the app: LSTM.** It is the most accurate (99.85 %, one mistake in 654 clips), the most robust
  to noise (98.3 % at 10 dB), and fast (30 ms). It is the app's default. The CNN is second and the
  fastest (8 ms). Expect less from a real microphone (section 3).
- **For open Arabic transcription: Wav2Vec 2.0**, with the lowest WER (26.14 %) and CER (7.91 %).
- The SVM is accurate on clean audio but collapses with noise (32.7 % at 10 dB): its 208
  whole-clip averages get shifted by noise, while the sequence models still see the shape of the
  words.

### Error analysis
**Pretrained models fail by hearing the wrong word, not by acting wrongly.** Their precision
(90–94 %) is higher than their recall (62–90 %). Of the 495 commands they got wrong between them,
494 became "not understood" and only 1 became a wrong action. Examples from
`outputs/results/command_predictions.csv`:
- Whisper mishears «الصوت» («وطي الصوت» → «وطيس» or «وطاية ساوت»), so 78 of its 144 volume commands
  were wrong. It also cut the short «وقف» down to «و».
- All four struggle with the shortest words. «وقف» failed on 67–94 % of clips, depending on the model
  (often heard as «و»), and «شغل» on 33–78 % («شغان», «شغً»). A one-syllable command gives the
  acoustic model very little to work with. «ارجع» was missed every time by XLS-R and HuBERT, and
  half the time by the other two.
- HuBERT's word splitting (section 1) breaks phrase matching: 49 of 90 PREVIOUS commands were missed.

**Custom models:**
- The LSTM's only mistake was a non-command clip heard as PLAY.
- The CNN's most common mistake is PREVIOUS heard as NEXT (5 clips). The SVM mixes up volume up and
  volume down (13 clips).
- The HMM missed 86 of 504 commands and took 68 for a different command, most often PAUSE as PREVIOUS
  (13), NEXT as PREVIOUS (11) and VOLUME_UP as VOLUME_DOWN (11). It also fired on 15 of the 150
  non-command clips, the most of any model (the others: 1–11).

**Dialects** (`outputs/results/accuracy_by_dialect.csv`, clean audio, per test voice):

![dialect](../outputs/graphs/compare_accuracy_by_dialect.png)

No dialect is consistently hard for every model. The Egyptian voice is the hardest for the SVM (77 %),
yet the easiest for Whisper (84 %). The Lebanese voice is the weakest for Whisper (69 %) and the HMM
(50 %), yet the easiest for Wav2Vec 2.0 (94 %). The LSTM scores 100 % on all six. Note that the TTS
voices read the same Modern Standard and Egyptian-style phrases with a regional accent. They are not
dialect speakers choosing their own words, so this tests accent, not vocabulary.

**Background noise:** white noise added at 10 dB and 0 dB SNR. Every model drops. The LSTM (81.65 %)
and CNN (65.4 %) stay ahead at 0 dB. All four custom models were trained with noisy copies of the
clips, but that did not rescue the SVM. Whisper starts inventing words in noise («شهر عليك أهونية»
for «شغل الأغنية»).

## 3. Limitations
1. **Command audio is synthetic.** The custom models were trained and tested on TTS voices (real
   speech appears only as UNKNOWN). Test voices were never trained on, but real people speak less
   cleanly and more variably, so accuracy with a real microphone is lower. In an informal check on
   12 short microphone recordings, the retrained LSTM caught 4 of 7 commands and wrongly fired on
   3 of 5 other phrases. What was said was judged from the pretrained models' transcriptions, so
   treat this as a warning sign, not a measurement. A small labelled real test set (each team member
   saying each command a few times) is the most valuable next step.
2. **The task is easy for the LSTM.** Its validation accuracy is about 98 % within 3 epochs (training
   curves), so 99.85 % says little about harder, real conditions. The CNN learns more slowly, and its
   validation accuracy jumps around between epochs.
3. **Possible overlap** between the pretrained checkpoints' fine-tuning data and the transcription
   test (section 1).
4. Noise is white noise only; other background sounds (speech, music, a fan) were not tested.

## 4. Deliverables map
| Item | Where |
|---|---|
| Pretrained predictions / results | `outputs/results/pretrained_predictions.csv`, `pretrained_results.csv` |
| Custom predictions / results | `outputs/results/custom_predictions.csv`, `custom_results.csv` |
| All models, commands (clean + noise) | `outputs/results/command_predictions.csv`, `final_evaluation.csv`, `accuracy_by_dialect.csv`, `confidence_calibration.csv` |
| Training graphs, confusion matrices | `outputs/graphs/training_{cnn,lstm}.png`, `confusion_*.png` |
| Comparison graphs | `outputs/graphs/compare_*.png` |
| Hyperparameter search logs | `outputs/reports/custom_training.json` |
| Saved models | `models_saved/` |
| Real-time (live microphone) tests | The app writes them to `outputs/realtime/` (voice recordings, so not in the repository) |
| GUI screenshots | `docs/screenshots/app_*.png` |
