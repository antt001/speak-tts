"""Hebrew text -> stressed IPA for the Noa voice.

Renikud (the G2P model Noa was trained with) reads plain Hebrew. What it can't
read is handled here first, because the voice silently drops unknown characters:
numbers are written out as Hebrew words, and English words and file names become
English IPA, so one voice reads all of it.
"""

import re
from typing import Callable

# ---------- numbers ----------
# Feminine forms: the ones used for counting, and for שניות, דקות, שעות and most things technical text counts.
FEM = "אפס אחת שתיים שלוש ארבע חמש שש שבע שמונה תשע עשר".split()
MASC = "אפס אחד שניים שלושה ארבעה חמישה שישה שבעה שמונה תשעה עשרה".split()
TENS = "- - עשרים שלושים ארבעים חמישים שישים שבעים שמונים תשעים".split()
THOUSANDS = "- אלף אלפיים שלושת ארבעת חמשת ששת שבעת שמונת תשעת עשרת".split()


def _join(parts):  # the last part takes "and": מאה עשרים ושלוש
    return " ".join(parts[:-1] + ["ו" + parts[-1]]) if len(parts) > 1 else parts[0]


def _below_1000(n, fem):
    ones, parts = (FEM if fem else MASC), []
    if n >= 100:
        h = n // 100
        parts.append("מאה" if h == 1 else "מאתיים" if h == 2 else FEM[h] + " מאות")
        n %= 100
    if n > 19:
        parts.append(TENS[n // 10])
        n %= 10
    if n > 10:
        unit = "שתים" if fem and n == 12 else "שנים" if n == 12 else ones[n - 10]
        parts.append(unit + (" עשרה" if fem else " עשר"))
    elif n:
        parts.append(ones[n])
    return parts


def number(n):
    """0 <= n < 1e9 as Hebrew words."""
    if n == 0:
        return FEM[0]
    parts = []
    m, n = divmod(n, 1_000_000)
    if m:
        parts.append("מיליון" if m == 1 else "שני מיליון" if m == 2 else _join(_below_1000(m, False)) + " מיליון")
    k, n = divmod(n, 1000)
    if k:
        parts.append(THOUSANDS[k] + (" אלפים" if k > 2 else "") if k <= 10 else _join(_below_1000(k, False)) + " אלף")
    return _join(parts + _below_1000(n, True))


def _digits(s):  # one run of digits; long ids and leading zeros are read digit by digit
    if len(s) > 9 or (len(s) > 1 and s[0] == "0"):
        return " ".join(FEM[int(c)] for c in s)
    return number(int(s))


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)                         # 1,900
    text = re.sub(r"([$₪€])\s?(\d+(?:\.\d+)?)", r"\2\1", text)                  # $5 -> 5$
    text = re.sub(r"(?<![\d-])(\d+)\s?[-–]\s?(\d+)(?![\d-])", r"\1 עד \2", text)  # 5-10
    text = re.sub(r"(?<![\w-])[-−](?=\d)", "מינוס ", text)
    text = re.sub(r"(?<=\d)\.(?=\d)", " נקודה ", text)                          # 1.5, 1.10.0
    text = re.sub(r"(?<=\d)[-–/:](?=\d)", " ", text)                            # dates, times, 44/44
    for sign, word in (("%", "אחוז"), ("$", "דולר"), ("₪", "שקל"), ("€", "אירו")):
        text = re.sub(r"(?<=\d)\s?" + re.escape(sign), " " + word, text)
    text = re.sub(r"(?<![\w.])2(?=\s+[א-ת])(?!\s+(?:נקודה|עד|אחוז)\b)", "שתי", text)  # 2 דקות
    text = re.sub(r"(?<=[א-ת])[-־](?=[0-9])", "", text)                         # ב-60 -> בשישים
    # ASCII digits only: \d also matches other scripts' digits
    return re.sub(r"[0-9]+", lambda m: f"{_digits(m.group())} ", re.sub(r"(?<=[^\sא-ת0-9])(?=[0-9])", " ", text))


# ---------- English inside Hebrew ----------
_TOKEN = r"(?=[0-9._/:@#+~-]*[A-Za-z])[A-Za-z0-9._/@#+~](?:[A-Za-z0-9._/:@#+~'-]*[A-Za-z0-9+#])?"
ENGLISH = re.compile(rf"{_TOKEN}(?:\s+{_TOKEN})*")
# A Hebrew prefix joined to an English word (ב-server, ה-API): Renikud has no word to read it from.
PREFIX = {"ב": "be", "ל": "le", "ה": "ha", "ו": "ve", "מ": "me", "ש": "ʃe", "כ": "ke"}
_PREFIXED = re.compile(r"(?<![א-ת])([בלהומשכ]{1,3})[-־]?$")


def english(text):
    """Spell out what espeak would skip or mumble: server.mjs -> server dot M J S."""
    text = re.sub(r"\.(?=[A-Za-z0-9])", " dot ", text)
    text = text.replace("/", " slash ").replace("@", " at ").replace("+", " plus ").replace("#", " sharp ")
    words = re.sub(r"[_:~-]+", " ", text).split()
    return " ".join(" ".join(w.upper()) if re.fullmatch(r"[b-df-hj-np-tv-xz]{2,5}", w) else w for w in words)


def to_ipa(text: str, g2p: Callable[[str], str], espeak: Callable[[str], str]) -> str:
    """IPA for Hebrew `text`: `g2p` reads the Hebrew parts, `espeak` the English ones."""
    # vowel marks (Renikud works from plain letters) and bidi control characters
    text = re.sub(r"[\u0591-\u05bd\u05bf-\u05c7\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)
    out, at = [], 0
    for m in ENGLISH.finditer(text):
        out += [_hebrew(text[at:m.start()], g2p, before_english=True), espeak(english(m.group())).strip()]
        at = m.end()
    return "".join(out + [_hebrew(text[at:], g2p)])


def _hebrew(text, g2p, before_english=False):
    tail = ""
    if before_english and (p := _PREFIXED.search(text)):
        text, tail = text[:p.start()], "".join(PREFIX[c] for c in p.group(1))
    text = re.sub(r"\s+", " ", numbers(text).replace("\u05be", "-"))
    text = re.sub(r"(?<=[א-ת])-(?=[א-ת])", " ", text)
    return (g2p(text) if text.strip() else text) + tail
