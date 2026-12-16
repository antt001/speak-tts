"""Hebrew diacritization (nikud): TTS phonemizers read vowelized Hebrew far better.

Optional, and not used by the default Hebrew voice (Noa): only chatterbox and
other piper Hebrew voices read it. Needs dicta-onnx, installed without its pins
(it wants an older onnxruntime than Noa does). Without it, those read Hebrew
unvowelized, which is understandable but mispronounces more words.
"""

import os
import re
import sys
import types
from importlib import metadata

from ..download import DATA_HOME, download

DICTA_MODEL_DEFAULT = os.path.join(DATA_HOME, "speak", "dicta-1.0.int8.onnx")
DICTA_MODEL_URL = ("https://github.com/thewh1teagle/dicta-onnx/releases/download/"
                   "model-files-v1.0/dicta-1.0.int8.onnx")
# fetched once here instead of by dicta-onnx from the Hugging Face Hub on every
# load; pinned to a revision so it always matches the model above
TOKENIZER_PATH = os.path.join(DATA_HOME, "speak", "dicta-tokenizer.json")
TOKENIZER_URL = ("https://huggingface.co/dicta-il/dictabert-large-char-menaked/resolve/"
                 "4dfc20b94565d7868e1c8c00bf039d38c071a062/tokenizer.json")
MIN_VERSION = (1, 0, 9)  # older releases call the tokenizer wrongly and always fail
INSTALL_HINT = "pip install tokenizers && pip install --no-deps 'dicta-onnx>=1.0.9' (see README)"


def _version_tuple(version: str) -> tuple[int, ...]:
    """"1.0.10" -> (1, 0, 10); only each part's leading digits count ("0rc1" -> 0)."""
    parts = []
    for p in version.split(".")[:3]:
        m = re.match(r"\d+", p)
        parts.append(int(m.group()) if m else 0)
    return tuple(parts)


def _skip(reason: str):
    print(f"speak: {reason} — reading Hebrew without nikud (vowel marks)", file=sys.stderr)
    return None


def load_dicta():
    """Load the dicta diacritizer, or return None (with a notice) when it is
    unavailable. Model files are fetched on first Hebrew use."""
    try:
        installed = metadata.version("dicta-onnx")
    except metadata.PackageNotFoundError:
        return _skip(f"dicta-onnx is not installed; {INSTALL_HINT}")
    if _version_tuple(installed) < MIN_VERSION:
        return _skip(f"dicta-onnx {installed} is broken; upgrade to >= "
                     f"{'.'.join(map(str, MIN_VERSION))} ({INSTALL_HINT})")

    dicta_model = os.path.expanduser(os.environ.get("DICTA_MODEL", DICTA_MODEL_DEFAULT))
    if not os.path.exists(dicta_model):
        if dicta_model != DICTA_MODEL_DEFAULT:  # custom path: never download over it
            return _skip(f"dicta model not found at {dicta_model}")
        try:
            download(DICTA_MODEL_URL, dicta_model, "dicta Hebrew diacritics model (~300MB, one-time)")
        except OSError as e:
            return _skip(f"dicta download failed ({e})")
    if not os.path.exists(TOKENIZER_PATH):
        try:
            download(TOKENIZER_URL, TOKENIZER_PATH, "dicta tokenizer (~1MB, one-time)")
        except OSError as e:
            return _skip(f"dicta tokenizer download failed ({e})")

    import dicta_onnx.model as dicta_model_mod
    from dicta_onnx import Dicta
    from tokenizers import Tokenizer

    # dicta-onnx loads its tokenizer with Tokenizer.from_pretrained(<hub name>),
    # a network round-trip on every start. Hand it our local copy instead. If a
    # future dicta-onnx loads it differently, this is a no-op and it just goes
    # online again.
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    original = getattr(dicta_model_mod, "Tokenizer", None)
    dicta_model_mod.Tokenizer = types.SimpleNamespace(from_pretrained=lambda *_a, **_k: tokenizer)
    try:
        return Dicta(dicta_model)
    finally:
        dicta_model_mod.Tokenizer = original
