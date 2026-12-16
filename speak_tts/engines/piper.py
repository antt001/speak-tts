"""piper: fast deterministic CPU voices; the engine for Hebrew and Russian."""

import os
import sys

import numpy as np

from ..download import DATA_HOME
from .dicta import load_dicta

LANGS = {"en", "he", "ru"}
PIPER_VOICE_DIR = os.environ.get("SPEAK_VOICE_DIR", os.path.join(DATA_HOME, "piper", "voices"))
PIPER_VOICES = {  # override per-language with SPEAK_PIPER_VOICE_<LANG> (name or path)
    "en": "en_US-lessac-medium",
    "he": "he_IL-saspeech-medium",
    "ru": "ru_RU-irina-medium",
}


def make_synth(lang: str):
    """Load a piper voice for `lang`; returns (synth, sample_rate)."""
    from piper import PiperVoice

    name = os.environ.get(f"SPEAK_PIPER_VOICE_{lang.upper()}", PIPER_VOICES[lang])
    path = os.path.expanduser(name)
    if os.path.sep not in path:
        path = os.path.join(PIPER_VOICE_DIR, f"{name}.onnx")
    if not os.path.exists(path):
        if os.path.sep in os.path.expanduser(name):  # explicit path: never download over it
            print(f"speak: piper voice not found: {path}", file=sys.stderr)
            raise SystemExit(1)
        import pathlib

        from piper.download_voices import download_voice

        os.makedirs(PIPER_VOICE_DIR, exist_ok=True)
        print(f"speak: downloading piper voice {name} (~60MB, one-time)\n"
              f"  → {PIPER_VOICE_DIR}", file=sys.stderr)
        try:
            download_voice(name, pathlib.Path(PIPER_VOICE_DIR))
        except Exception as e:  # noqa: BLE001 — bad name and network errors alike
            print(f"speak: voice download failed: {e}", file=sys.stderr)
            raise SystemExit(1) from None
    voice = PiperVoice.load(path)

    # piper's Hebrew phonemization is far better on vowelized text
    dicta = load_dicta() if lang == "he" else None

    def synth(chunk: str):
        if dicta is not None:
            chunk = dicta.add_diacritics(chunk)
        parts = [c.audio_int16_array for c in voice.synthesize(chunk)]
        if not parts:
            return np.zeros((1, 1), dtype=np.int16)
        return np.concatenate(parts).reshape(1, -1)

    return synth, voice.config.sample_rate
