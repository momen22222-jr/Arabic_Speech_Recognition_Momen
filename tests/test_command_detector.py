import pytest

from app.command_detector import COMMAND_PHRASES, detect_command


@pytest.mark.parametrize("text,expected", [
    ("شغل", "PLAY"),
    ("شَغِّل الأغنية", "PLAY"),               # diacritics
    ("وقف", "PAUSE"),
    ("إيقاف الموسيقى", "PAUSE"),
    ("التالي", "NEXT"),
    ("الأغنية اللي بعدها", "NEXT"),
    ("الاغنيه التاليه", "NEXT"),             # taa marbuta / hamza spelling
    ("السابق", "PREVIOUS"),
    ("ارفع الصوت", "VOLUME_UP"),
    ("ارفع الصوت شوية لو سمحت", "VOLUME_UP"),  # extra words around the command
    ("وطي الصوت", "VOLUME_DOWN"),
    ("شغّل الأغنيه!", "PLAY"),               # punctuation
    ("ارفغ الصوت", "VOLUME_UP"),              # one-letter ASR slip
])
def test_detects_commands(text, expected):
    assert detect_command(text).command == expected


@pytest.mark.parametrize("text", ["", "   ", "ما هو الطقس اليوم", "كتب الطالب الدرس في المكتبة", "جلس على الكرسي"])
def test_rejects_non_commands(text):
    d = detect_command(text)
    assert d.command is None


def test_every_training_phrase_maps_to_its_command():
    for cmd, phrases in COMMAND_PHRASES.items():
        for p in phrases:
            d = detect_command(p)
            assert d.command == cmd and d.confidence == 1.0, (p, d)


def test_scores_cover_every_command():
    d = detect_command("ارفع الصوت")
    assert set(d.scores) == set(COMMAND_PHRASES) and d.scores["VOLUME_UP"] == 1.0
