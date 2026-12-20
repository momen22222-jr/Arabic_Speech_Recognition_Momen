"""Map recognised Arabic text to a voice command (Reem, part D).

    from app.command_detector import detect_command
    detect_command("شغّل الأغنية لو سمحت")   # -> Detection(command='PLAY', confidence=1.0)
    detect_command("ما هو الطقس اليوم")       # -> Detection(command=None, ...)  -> show "not understood"

Text is normalised with Momen's normalize_arabic_text (diacritics, tatweel, alef/ya variants,
punctuation), plus taa marbuta -> ha so "التالية"/"التاليه" match. Exact phrase matches score 1.0;
otherwise the best fuzzy match over word windows is used (handles ASR spelling slips). Below
MIN_CONFIDENCE, or when two commands are nearly tied, no command is returned.

COMMAND_PHRASES is also the vocabulary for the custom classifiers' TTS training data.
"""
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from src.preprocessing.text_preprocessing import normalize_arabic_text

COMMAND_PHRASES = {
    "PLAY": ["شغل", "شغل الأغنية", "تشغيل", "شغل الموسيقى", "ابدأ التشغيل"],
    "PAUSE": ["وقف", "إيقاف مؤقت", "وقف الأغنية", "إيقاف الموسيقى", "استنى"],
    "NEXT": ["التالي", "الأغنية التالية", "اللي بعدها", "الأغنية اللي بعدها", "بعدها"],
    "PREVIOUS": ["السابق", "الأغنية السابقة", "اللي قبلها", "الأغنية اللي قبلها", "ارجع"],
    "VOLUME_UP": ["ارفع الصوت", "علي الصوت", "زود الصوت", "صوت أعلى"],
    "VOLUME_DOWN": ["اخفض الصوت", "وطي الصوت", "قلل الصوت", "صوت أقل"],
}
# Extra spellings the detector accepts (not used for TTS training data).
EXTRA_PHRASES = {
    "PLAY": ["شغلها", "شغلي", "كمل", "استمر", "ابدا"],
    "PAUSE": ["اوقف", "ايقاف", "توقف", "بوز", "اسكت"],
    "NEXT": ["اللي بعده", "بعده", "الي بعدها", "التاليه", "تخطي"],
    "PREVIOUS": ["اللي قبله", "قبلها", "قبله", "الي قبلها", "رجوع"],
    "VOLUME_UP": ["ارفع", "على الصوت", "اعلى", "زود"],
    "VOLUME_DOWN": ["اخفض", "وطي", "قلل", "اوطى", "خفض الصوت"],
}
COMMANDS = list(COMMAND_PHRASES)
MIN_CONFIDENCE = 0.75
TIE_MARGIN = 0.05
MIN_FUZZY_LETTERS = 5


def normalize_command_text(text: str) -> str:
    return normalize_arabic_text(text).replace("ة", "ه")


_PHRASES = [(cmd, normalize_command_text(p))
            for table in (COMMAND_PHRASES, EXTRA_PHRASES) for cmd, ps in table.items() for p in ps]


@dataclass
class Detection:
    command: str | None
    confidence: float
    scores: dict = field(default_factory=dict)  # best text-match score per command (0-1, not probabilities)


def _phrase_score(words: list[str], phrase: str) -> float:
    n = len(phrase.split())
    padded = f" {' '.join(words)} "
    if f" {phrase} " in padded:
        return 1.0
    if len(phrase.replace(" ", "")) < MIN_FUZZY_LETTERS:
        return 0.0  # short words: one letter changes the meaning (علي vs اعلي), exact only
    best = 0.0
    for i in range(max(1, len(words) - n + 1)):
        window = " ".join(words[i:i + n])
        best = max(best, SequenceMatcher(None, window, phrase).ratio())
    return best


def detect_command(text: str, min_confidence: float = MIN_CONFIDENCE) -> Detection:
    words = normalize_command_text(text or "").split()
    if not words:
        return Detection(None, 0.0)
    best: dict[str, tuple[float, int]] = {}  # command -> (score, phrase length); longer exact phrase wins ties
    for cmd, phrase in _PHRASES:
        best[cmd] = max(best.get(cmd, (0.0, 0)), (_phrase_score(words, phrase), len(phrase)))
    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    cmd, (score, _) = ranked[0]
    runner_up = ranked[1][1][0]
    scores = {c: s for c, (s, _) in best.items()}
    if score < min_confidence or (score < 1.0 and score - runner_up < TIE_MARGIN):
        return Detection(None, score, scores)
    return Detection(cmd, score, scores)
