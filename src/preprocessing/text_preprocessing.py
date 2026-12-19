"""Arabic transcript normalization utilities."""
import re
import unicodedata

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_PUNCTUATION = re.compile(r"[،؛؟!.,:;\"'()\[\]{}<>ـ…ـ\-_/\\|]+")
_WHITESPACE = re.compile(r"\s+")

def normalize_arabic_text(text: str, remove_diacritics: bool = True) -> str:
    """Normalize common Arabic spelling variants without changing ة to ه."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace(_TATWEEL, "")
    if remove_diacritics:
        text = _DIACRITICS.sub("", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي")
    text = _PUNCTUATION.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return text
