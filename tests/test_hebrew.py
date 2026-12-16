import pytest

from speak_tts.hebrew import english, number, numbers, to_ipa
from speak_tts.text import normalize_text, prepare


@pytest.mark.parametrize("n,words", [
    (0, "אפס"), (2, "שתיים"), (12, "שתים עשרה"), (60, "שישים"), (123, "מאה עשרים ושלוש"),
    (1900, "אלף ותשע מאות"), (10000, "עשרת אלפים"), (64000, "שישים וארבעה אלף"), (2_000_000, "שני מיליון"),
])
def test_number(n, words):
    assert number(n) == words


@pytest.mark.parametrize("text,spoken", [
    ("60 שניות", "שישים שניות"), ("2 דקות", "שתי דקות"), ("1.5 שניות", "אחת נקודה חמש שניות"),
    ("עלה ל-95%", "עלה לתשעים וחמש אחוז"), ("1,900 תווים", "אלף ותשע מאות תווים"),
    ("5-10 דקות", "חמש עד עשר דקות"), ("$5", "חמש דולר"), ("007", "אפס אפס שבע"),
])
def test_numbers_in_text(text, spoken):
    assert " ".join(numbers(text).split()) == spoken


@pytest.mark.parametrize("text,spoken", [
    ("server.mjs", "server dot M J S"), ("pi-web", "pi web"), ("tts_engine.py", "T T S engine dot py"),
])
def test_english(text, spoken):
    assert english(text) == spoken


def ipa(text):  # markers instead of models: shows which reader gets which part
    return to_ipa(text, lambda t: f"<{t}>", lambda t: f"[{t}]")


def test_mixed_text_keeps_everything():
    assert ipa("הוספתי timeout של 60 שניות") == "<הוספתי >[timeout]< של שישים שניות>"


def test_prefix_joined_to_english():
    assert ipa("גם ה-API עובד") == "<גם >ha[API]< עובד>"


def test_vowel_marks():
    marked = "הַשֶּׁרֶת עוֹבֵד"
    assert normalize_text(marked) == marked  # used to become "ה ש ר ת עו ב ד"
    assert prepare(marked) == [marked]
    assert ipa(marked) == "<השרת עובד>"


def test_hebrew_hyphen():
    assert normalize_text("בית־ספר") == "בית-ספר"
    assert ipa("בית־ספר") == "<בית ספר>"
