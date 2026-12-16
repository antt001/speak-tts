"""kokoro: natural-sounding English on CPU (Kokoro-82M via kokoro-onnx)."""

import os
import sys

import numpy as np

from ..download import DATA_HOME, download

LANGS = {"en"}  # the other languages fall back to piper
MODEL_DIR = os.path.join(DATA_HOME, "speak", "kokoro")
URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODEL = "kokoro-v1.0.onnx"
VOICES = "voices-v1.0.bin"
DEFAULT_VOICE = "af_heart"  # override with SPEAK_KOKORO_VOICE
SAMPLE_RATE = 24000


def make_synth(lang: str):
    """Load Kokoro (kokoro-onnx); returns (synth, sample_rate)."""
    try:
        from kokoro_onnx import Kokoro
    except ImportError:
        print("speak: the kokoro engine is not installed (pip install kokoro-onnx); "
              "use --engine piper", file=sys.stderr)
        raise SystemExit(1) from None
    paths = {}
    for fname, label in ((MODEL, "Kokoro model (~310MB, one-time)"),
                         (VOICES, "Kokoro voices (~27MB, one-time)")):
        path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(path):
            try:
                download(URL + fname, path, label)
            except OSError as e:
                print(f"speak: kokoro download failed: {e}", file=sys.stderr)
                raise SystemExit(1) from None
        paths[fname] = path
    voice = os.environ.get("SPEAK_KOKORO_VOICE", DEFAULT_VOICE)
    kokoro = Kokoro(paths[MODEL], paths[VOICES])
    # the voice name's first letter is its accent: a = American, b = British
    accent = {"a": "en-us", "b": "en-gb"}.get(voice[:1])
    if voice not in kokoro.get_voices() or accent is None:
        english = sorted(v for v in kokoro.get_voices() if v[:1] in "ab")
        print(f"speak: {voice!r} is not an English kokoro voice; choose one of:\n  "
              + " ".join(english), file=sys.stderr)
        raise SystemExit(1)

    def synth(chunk: str):
        samples, _ = kokoro.create(chunk, voice=voice, speed=1.0, lang=accent)
        if samples.size == 0:
            return np.zeros((1, 1), dtype=np.int16)
        return (np.clip(samples, -1, 1) * 32767.0).astype(np.int16).reshape(1, -1)

    return synth, SAMPLE_RATE
