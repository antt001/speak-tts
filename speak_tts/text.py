"""Turn markdown/plain text into clean, TTS-sized chunks."""

import re

LANGS = ["en", "he", "ru"]
MAX_CHUNK = 280       # chars per model call (quality degrades beyond this)
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s")


def drop_indented_code(text: str) -> str:
    """Remove indented code blocks (4 spaces / tab, after a blank line) while
    keeping indented lines that belong to a list: nested items and continuation
    paragraphs."""
    out, in_list, in_code, prev_blank = [], False, False, True
    for line in text.split("\n"):
        if not line.strip():
            out.append(line)
            prev_blank = True
            continue
        if not line.startswith(("    ", "\t")):
            in_code = False
            in_list = bool(LIST_ITEM.match(line)) or (in_list and not prev_blank)
        elif in_code or (prev_blank and not in_list):
            in_code = True
            prev_blank = False
            continue
        out.append(line)
        prev_blank = False
    return "\n".join(out)


def strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " Code block skipped. ", text, flags=re.DOTALL)
    text = drop_indented_code(text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images -> alt
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links -> text
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)  # html comments
    text = re.sub(r"</?[A-Za-z][^>]*>", " ", text)  # html tags (not "a < b > c")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullets
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>+\s?", "", text, flags=re.MULTILINE)  # blockquotes
    text = re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)  # hr
    text = re.sub(r"^\s*\|?[-:| ]+\|[-:| ]*$", "", text, flags=re.MULTILINE)  # table rules
    text = text.replace("|", " , ")
    text = re.sub(r"(\*\*|\*|~~)(.+?)\1", r"\2", text)
    # underscore emphasis only at word edges, so snake_case names survive
    text = re.sub(r"(?<!\w)(__|_)(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", text)
    text = re.sub(r"https?://\S+", " link ", text)
    return text


def normalize_text(text: str) -> str:
    """Remove TTS trigger material: emoji/symbols the model turns into noises,
    and stacked punctuation ("!!!", "?!") that reliably causes yelling."""
    text = re.sub(r"[‘’‚‛′]", "'", text)  # curly apostrophes: "don’t" must stay one word
    text = text.replace("\u05be", "-")  # Hebrew hyphen
    # \u0591-\u05c7: Hebrew vowel marks aren't \w; a space in their place would split the word
    text = re.sub(r"[^\w\s\u0591-\u05c7.,!?;:()\[\]'\"«»„“”׳״%°$€₪&+=/@#*—–…-]", " ", text)
    text = re.sub(r"([!?])\1+", r"\1", text)
    text = re.sub(r"[!?]{2,}", "?", text)
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"\*+", " ", text)
    return text


def chunk_text(text: str, max_len: int = MAX_CHUNK) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    # sentence-ish split; covers Latin, Cyrillic, and Hebrew punctuation
    sentences = re.split(r"(?<=[.!?…;:])\s+", text)
    chunks, cur = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) > max_len and cur:  # oversized sentence starts its own chunk
            chunks.append(cur)
            cur = ""
        while len(s) > max_len:  # oversized sentence: split on commas/spaces
            cut = s.rfind(",", 0, max_len)
            if cut < max_len // 2:
                cut = s.rfind(" ", 0, max_len)
            if cut <= 0:
                cut = max_len - 1  # no break point: hard cut at exactly max_len
            chunks.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if cur and len(cur) + len(s) + 1 > max_len:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    # merge tiny chunks into neighbors — near-empty inputs make the model ramble
    merged: list[str] = []
    for c in chunks:
        if merged and (len(c) < 30 or len(merged[-1]) < 30) and len(merged[-1]) + len(c) + 1 <= max_len:
            merged[-1] = f"{merged[-1]} {c}"
        else:
            merged.append(c)
    return merged


def detect_lang(text: str) -> str:
    """Script-based detection — en/he/ru use disjoint alphabets."""
    counts = [
        ("he", len(re.findall(r"[֐-׿]", text))),
        ("ru", len(re.findall(r"[Ѐ-ӿ]", text))),
        ("en", len(re.findall(r"[A-Za-z]", text))),
    ]
    lang, n = max(counts, key=lambda c: c[1])
    return lang if n else "en"


def looks_like_markdown(text: str) -> bool:
    return bool(re.search(r"^#{1,6}\s|```|\[.+\]\(.+\)", text, flags=re.MULTILINE))


def prepare(text: str, is_markdown: bool = False) -> list[str]:
    """Full pipeline: strip markdown (if any), normalize, chunk."""
    if is_markdown or looks_like_markdown(text):
        text = strip_markdown(text)
    return chunk_text(normalize_text(text))
