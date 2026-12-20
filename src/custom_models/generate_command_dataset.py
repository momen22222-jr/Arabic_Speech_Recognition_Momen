"""Build the Arabic voice-command dataset for the custom classifiers (Moaz's part).

Common Voice has no spoken commands, so command clips are synthesised with Microsoft's neural
Arabic voices (edge-tts, needs internet; 32 voices, 16 countries, one male + one female each),
3 speaking-rate/pitch variants per phrase. Non-command sentences from the same voices and
Momen's Common Voice clips form the UNKNOWN class, so "synthetic voice" is not a shortcut
for "command".

Splits are by voice (speaker separation, like Momen's split). Test voices are never seen in
training; their country's other-gender voice may be.

    python -m src.custom_models.generate_command_dataset          # resumable, skips existing clips
Outputs: data/commands/audio/*.wav (16 kHz mono, git-ignored), data/commands/commands_manifest.csv
"""
import asyncio
import tempfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from app.command_detector import COMMAND_PHRASES
from src.preprocessing.audio_preprocessing import load_and_preprocess_audio, save_wav
from src.preprocessing.dataset_loader import ROOT, load_manifest

OUT = ROOT / "data" / "commands"
AUDIO = OUT / "audio"
MANIFEST = OUT / "commands_manifest.csv"
UNKNOWN = "UNKNOWN"

TEST_VOICES = ["ar-EG-ShakirNeural", "ar-SA-ZariyahNeural", "ar-MA-JamalNeural",
               "ar-LB-LaylaNeural", "ar-IQ-BasselNeural", "ar-AE-FatimaNeural"]
VALIDATION_VOICES = ["ar-JO-SanaNeural", "ar-TN-HediNeural", "ar-KW-NouraNeural",
                     "ar-YE-SalehNeural", "ar-DZ-AminaNeural"]
VARIANTS = [("+0%", "+0Hz"), ("-15%", "-8Hz"), ("+15%", "+8Hz")]
NON_COMMANDS = ["مرحبا كيف حالك", "ما اسمك", "الجو جميل اليوم", "افتح الباب", "أين المفتاح",
                "شكرا جزيلا", "صباح الخير", "كم الساعة الآن", "أنا جائع", "اقرأ الكتاب"]


def voice_split(voice: str) -> str:
    return "test" if voice in TEST_VOICES else "validation" if voice in VALIDATION_VOICES else "train"


def plan_clips(voices):
    rows = []
    for v in voices:
        name = v["ShortName"]
        items = [(cmd, i, p, k) for cmd, ps in COMMAND_PHRASES.items()
                 for i, p in enumerate(ps) for k in range(len(VARIANTS))]
        items += [(UNKNOWN, i, p, 0) for i, p in enumerate(NON_COMMANDS)]
        for label, i, phrase, k in items:
            sample_id = f"{name.replace('Neural', '')}_{label}_{i}_{k}"
            rows.append({"sample_id": sample_id, "audio_path": f"data/commands/audio/{sample_id}.wav",
                         "label": label, "phrase": phrase, "voice": name, "locale": v["Locale"],
                         "gender": v["Gender"].lower(), "rate": VARIANTS[k][0], "pitch": VARIANTS[k][1],
                         "source": "tts", "split": voice_split(name)})
    return rows


async def synthesize(rows, concurrency=8):
    import edge_tts
    sem = asyncio.Semaphore(concurrency)
    failed = []
    bar = tqdm(total=len(rows), desc="Synthesising")

    async def one(r):
        out = ROOT / r["audio_path"]
        async with sem:
            if not out.exists():
                for attempt in range(3):
                    try:
                        with tempfile.TemporaryDirectory() as tmp:
                            mp3 = Path(tmp) / "clip.mp3"
                            await edge_tts.Communicate(r["phrase"], r["voice"], rate=r["rate"],
                                                       pitch=r["pitch"]).save(str(mp3))
                            wave, sr, _ = load_and_preprocess_audio(str(mp3))
                        save_wav(wave, out, sr)
                        break
                    except Exception as e:  # network hiccups: retry, then record the failure
                        if attempt == 2:
                            failed.append((r["sample_id"], repr(e)))
                        await asyncio.sleep(1 + attempt)
        bar.update(1)

    await asyncio.gather(*(one(r) for r in rows))
    bar.close()
    return failed


# Per split, about one command class's size, so UNKNOWN does not swamp the 6 commands. The command
# test set takes its Common Voice clips from the official test split, for many unseen voices.
CV_UNKNOWN_PER_SPLIT = {"train": 315, "validation": 75, "test": 90}
CV_SOURCE = {"train": "train", "validation": "validation", "official_test": "test"}


def common_voice_unknowns():
    """A random sample of Momen's Common Voice clips as UNKNOWN, keeping his speaker-separated split."""
    cv = load_manifest()
    cv = cv[cv.split.isin(CV_SOURCE)].assign(split=lambda d: d.split.map(CV_SOURCE))
    cv = pd.concat(g.sample(min(len(g), CV_UNKNOWN_PER_SPLIT[s]), random_state=42) for s, g in cv.groupby("split"))
    return [{"sample_id": r.sample_id, "audio_path": Path(r.audio_path).relative_to(ROOT).as_posix(),
             "label": UNKNOWN, "phrase": r.transcript, "voice": f"cv_{str(r.client_id)[:10]}",
             "locale": "ar-CV", "gender": str(r.gender), "rate": "", "pitch": "",
             "source": "common_voice", "split": r.split} for r in cv.itertuples()]


def main():
    import edge_tts
    voices = [v for v in asyncio.run(edge_tts.list_voices()) if v["Locale"].startswith("ar-")]
    voices.sort(key=lambda v: v["ShortName"])
    missing = set(TEST_VOICES + VALIDATION_VOICES) - {v["ShortName"] for v in voices}
    if missing:
        raise RuntimeError(f"Voices no longer offered by edge-tts: {sorted(missing)}")
    AUDIO.mkdir(parents=True, exist_ok=True)
    rows = plan_clips(voices)
    failed = asyncio.run(synthesize(rows))
    bad = {s for s, _ in failed}
    rows = [r for r in rows if r["sample_id"] not in bad] + common_voice_unknowns()
    df = pd.DataFrame(rows)
    df.to_csv(MANIFEST, index=False, encoding="utf-8")
    print(f"{len(df)} clips, {len(failed)} failed to synthesise")
    print(pd.crosstab(df.label, df.split, margins=True))
    if failed:
        print("Failed (re-run to retry):", failed[:5])


if __name__ == "__main__":
    main()
