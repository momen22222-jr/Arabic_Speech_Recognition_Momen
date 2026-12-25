# Final evaluation report

All numbers come from files written by the scripts; nothing is typed in by hand. Re-run with
`python -m src.models.run_pretrained_eval`, `python -m src.custom_models.train_custom_models`,
`python -m src.evaluation.compare_models`, then open `notebooks/model_comparison.ipynb`.
Hardware: laptop, NVIDIA T1200 (4 GB), Windows 11, Python 3.12, PyTorch 2.14 (CUDA 12.6).

## 1. Arabic transcription (pretrained models)

Momen's Common Voice 18 test split: 55 clips, 3 speakers never in his train split.
Source: `outputs/results/pretrained_results.csv`.

| Model | Checkpoint | WER % | CER % | Exact match % | ms / clip | Real-time factor |
|---|---|---:|---:|---:|---:|---:|
| Wav2Vec 2.0 | jonatasgrosman/wav2vec2-large-xlsr-53-arabic | **4.42** | **1.12** | 83.6 | 101 | 0.025 |
| XLS-R | AndrewMcDowell/wav2vec2-xls-r-300m-arabic | 17.35 | 4.34 | 40.0 | 99 | 0.025 |
| Whisper | openai/whisper-small | 26.87 | 7.76 | 34.6 | 732 | 0.18 |
| HuBERT | jonatasgrosman/exp_w2v2t_ar_hubert_s290 | 172.79 | 27.83 | 16.4 | 101 | 0.025 |

![WER/CER](../outputs/graphs/compare_wer_cer.png)

**Read with care:**
- **The Wav2Vec 2.0 score is almost certainly inflated.** That checkpoint was fine-tuned on Common
  Voice 6.1 Arabic, whose recordings are part of the Common Voice 18 train split Momen's test split
  comes from. Its published WER on its own held-out Common Voice test set is 39.6 %, not 4.4 %.
  XLS-R and HuBERT (fine-tuned on Common Voice 7.0) may be affected the same way. Only Whisper is
  clearly not tuned on these clips.
- **HuBERT's WER above 100 % is the checkpoint, not the code.** It inserts spaces inside words
  («بل نحن محرومون» → «ب ال ن ح ن م ح ر م ون»), and every split adds word errors. The model author's
  own transcriptions in the model repo show the same behaviour. Its CER (27.8 %) is the fairer view.
- 55 clips from 3 speakers is a small test set: these numbers show the ranking, not precise values.

## 2. Voice-command recognition (all 8 models)

Test set: 619 clips. 504 are commands spoken by 6 TTS voices that no custom model was trained on
(Egypt, Saudi Arabia, Morocco, Lebanon, Iraq, UAE), and 115 are "UNKNOWN": non-command sentences
from those voices plus Common Voice test speakers. Pretrained models transcribe and then use
`app/command_detector.py`; custom models classify directly. Source: `outputs/results/final_evaluation.csv`.

| Model | Type | Accuracy % | Precision % | Recall % | F1 % | ms / command | Accuracy at 10 dB SNR | Accuracy at 0 dB SNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **LSTM** | custom | **99.35** | **99.44** | **99.43** | **99.43** | 16 | **96.8** | **79.5** |
| CNN | custom | 98.22 | 98.12 | 98.31 | 98.21 | **6** | 86.6 | 68.8 |
| SVM | custom | 94.51 | 94.33 | 94.10 | 94.20 | 11 | 27.0 | 18.9 |
| Wav2Vec 2.0 | pretrained | 90.47 | 94.46 | 90.17 | 91.62 | 36 | 78.0 | 41.8 |
| XLS-R | pretrained | 85.30 | 92.97 | 85.38 | 87.54 | 34 | 78.7 | 49.9 |
| Whisper | pretrained | 78.03 | 91.71 | 75.35 | 78.95 | 400 | 54.9 | 37.8 |
| HMM | custom | 75.28 | 77.53 | 76.79 | 76.27 | 10 | 63.3 | 50.4 |
| HuBERT | pretrained | 63.81 | 89.14 | 62.00 | 68.33 | 35 | 33.9 | 19.9 |

Precision, recall and F1 are macro averages over the 7 classes, on clean audio. Time is per clip,
for features plus model (plus decoding for pretrained models), GPU synchronised. In the app, the
measured response time also includes saving the recording and updating the window.

![accuracy](../outputs/graphs/compare_command_accuracy.png)
![noise](../outputs/graphs/compare_noise_robustness.png)
![latency](../outputs/graphs/compare_latency.png)

### Which model is best?
- **For the app: LSTM.** It is the most accurate (99.4 %), the most robust to noise (96.8 % at
  10 dB), and fast (16 ms). It is the app's default. CNN is a close second and the fastest.
- **For open Arabic transcription: Wav2Vec 2.0**, though its WER is inflated by test overlap (see
  section 1). Whisper-small is the only one tested on audio it surely never saw: 26.9 % WER.
- The SVM is accurate on clean audio but collapses with noise (27 % at 10 dB): its 208
  whole-clip averages get shifted by noise, while the sequence models still see the shape of the
  words.

### Error analysis
**Pretrained models fail by hearing the wrong word, not by acting wrongly.** Their precision
(89–94 %) is much higher than their recall (62–90 %): a misheard command usually becomes "not
understood", not a wrong action. Examples from `outputs/results/command_predictions.csv`:
- Whisper hears «الصوت» as «سوط» or «ساوت» («وطي الصوت» → «وطاية ساوت»), so 78 of its 144 volume
  commands were missed. It also cut the short «وقف» down to «و».
- All three CTC models struggle most with the shortest words: «وقف» → «و», «شغل» → «شغان»/«شغً».
  A one-syllable command gives the acoustic model very little to work with. «ارجع» and «استنى»
  (dialect words) are also often missed by XLS-R.
- HuBERT's word splitting (section 1) breaks phrase matching: 49 of 90 PREVIOUS commands were missed.

**Custom models:** HMM mainly confuses NEXT with PREVIOUS (25 clips): «اللي بعدها» and «اللي قبلها»
differ in one middle word, and a 5–8 state HMM per class can't tell them apart. HMM also wrongly
fires a command on 45 of 115 non-command clips (UNKNOWN), against 2–5 for every other model.

**Dialects** (`outputs/results/accuracy_by_dialect.csv`, clean audio, per test voice):

![dialect](../outputs/graphs/compare_accuracy_by_dialect.png)

No dialect is consistently hard for every model. The Egyptian voice is the hardest for SVM (83 %)
and CNN (96 %), yet the easiest for Whisper (84 %) and HuBERT (65 %). The Lebanese voice is the
weakest for Whisper (69 %) and the HMM (64 %). Note that the TTS voices read the same Modern
Standard and Egyptian-style phrases with a regional accent. They are not dialect speakers
choosing their own words, so this tests accent, not vocabulary.

**Background noise:** white noise added at 10 dB and 0 dB SNR. Every model drops. At 0 dB, LSTM
(79.5 %) and CNN (68.8 %) stay well ahead, because their training data was augmented with noise.
Whisper starts inventing words in noise («شهر عليك أهونية» for «شغل»).

## 3. Limitations
1. **Command audio is synthetic.** The custom models were trained and tested on TTS voices (real
   speech appears only as UNKNOWN). Test voices were never trained on, but real people speak less
   cleanly and more variably, so expect lower accuracy with a real microphone. The pretrained
   models were trained on real speech and might hold up better there; this was not measured.
   Recording a small real test set (each team member saying each command a few times) is the
   most valuable next step.
2. **The task saturates.** Validation accuracy reaches ~99 % within 3 epochs (training curves), so
   differences between CNN and LSTM on clean audio are within a handful of clips.
3. **Possible overlap** between the pretrained checkpoints' fine-tuning data and Momen's test split (section 1).
4. **Small ASR test set** (55 clips, 3 speakers) from Momen's 300-clip quick run; run
   `prepare_dataset` on the full corpus for a firmer WER ranking.
5. Noise is white noise only; other background sounds (speech, music, a fan) were not tested.

## 4. Deliverables map
| Item | Where |
|---|---|
| Pretrained predictions / results | `outputs/results/pretrained_predictions.csv`, `pretrained_results.csv` |
| Custom predictions / results | `outputs/results/custom_predictions.csv`, `custom_results.csv` |
| All models, commands (clean + noise) | `outputs/results/command_predictions.csv`, `final_evaluation.csv`, `accuracy_by_dialect.csv` |
| Training graphs, confusion matrices | `outputs/graphs/training_{cnn,lstm}.png`, `confusion_*.png` |
| Comparison graphs | `outputs/graphs/compare_*.png` |
| Hyperparameter search logs | `outputs/reports/custom_training.json` |
| Saved models | `models_saved/` |
| Real-time (live microphone) tests | `outputs/realtime/realtime_log.csv` + `rec_*.wav`, summarised in `notebooks/model_comparison.ipynb` section 5 |
| GUI screenshots | `docs/screenshots/app_*.png` |
