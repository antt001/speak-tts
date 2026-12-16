"""piper: fast CPU voices; the engine for Hebrew and Russian.

Hebrew defaults to Noa, which expects Renikud's phonemes rather than the ones
piper makes itself, so its text goes through :mod:`speak_tts.hebrew`.
"""

import os
import re
import sys
import unicodedata

import numpy as np

from ..download import DATA_HOME, download
from ..hebrew import to_ipa
from .dicta import load_dicta

LANGS = {"en", "he", "ru"}
PIPER_VOICE_DIR = os.environ.get("SPEAK_VOICE_DIR", os.path.join(DATA_HOME, "piper", "voices"))
PIPER_VOICES = {  # override per-language with SPEAK_PIPER_VOICE_<LANG> (name or path)
    "en": "en_US-lessac-medium",
    "he": "he_IL-noa-medium",
    "ru": "ru_RU-irina-medium",
}
# Not in piper's own catalog, so fetched from its author; both pinned to a revision
NOA = "he_IL-noa-medium"
NOA_URL = ("https://huggingface.co/thewh1teagle/piper-he-noa/resolve/"
           "23f8e06909e9a1e562a50f99df63e3785451379a/")
RENIKUD_PATH = os.path.join(DATA_HOME, "speak", "renikud.onnx")
RENIKUD_URL = ("https://huggingface.co/renikud/renikud/resolve/"
               "a59c632c8cbac0f8c63f298cad77ef3a3a2547c9/model.onnx")
SENTENCE_GAP = 0.3  # seconds between sentences within a chunk


def _fetch(url: str, path: str, label: str):
    if not os.path.exists(path):
        try:
            download(url, path, label)
        except OSError as e:
            print(f"speak: {label} download failed: {e}", file=sys.stderr)
            raise SystemExit(1) from None


def _make_noa_synth(voice):
    from piper.phonemize_espeak import EspeakPhonemizer
    from renikud_onnx import G2P

    _fetch(RENIKUD_URL, RENIKUD_PATH, "Renikud Hebrew pronunciation model (~20MB, one-time)")
    g2p = G2P(RENIKUD_PATH)
    espeak = EspeakPhonemizer()
    known = voice.config.phoneme_id_map
    gap = np.zeros(int(voice.config.sample_rate * SENTENCE_GAP), dtype=np.int16)

    def english_ipa(text: str) -> str:
        return " ".join("".join(sentence) for sentence in espeak.phonemize("en-us", text))

    def synth(chunk: str):
        parts = []
        for sentence in re.split(r"(?<=[.!?…])\s+", chunk):
            ipa = unicodedata.normalize("NFD", to_ipa(sentence, g2p.phonemize, english_ipa))
            phonemes = [c for c in ipa if c in known]
            if not any(c.isalpha() for c in phonemes):
                continue
            audio = voice.phoneme_ids_to_audio(voice.phonemes_to_ids(phonemes))
            audio = np.asarray(audio[0] if isinstance(audio, tuple) else audio).reshape(-1)
            parts += [gap] * bool(parts) + [(np.clip(audio, -1, 1) * 32767.0).astype(np.int16)]
        if not parts:
            return np.zeros((1, 1), dtype=np.int16)
        return np.concatenate(parts).reshape(1, -1)

    return synth


def make_synth(lang: str):
    """Load a piper voice for `lang`; returns (synth, sample_rate)."""
    from piper import PiperVoice

    name = os.environ.get(f"SPEAK_PIPER_VOICE_{lang.upper()}", PIPER_VOICES[lang])
    path = os.path.expanduser(name)
    if os.path.sep not in path:
        path = os.path.join(PIPER_VOICE_DIR, f"{name}.onnx")
        if name == NOA:  # config first: a voice file without one can't be loaded
            _fetch(f"{NOA_URL}{NOA}.onnx.json", f"{path}.json", "Noa voice settings")
            _fetch(f"{NOA_URL}{NOA}.onnx", path, "Noa Hebrew voice (~77MB, one-time)")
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

    if os.path.basename(path) == f"{NOA}.onnx":
        return _make_noa_synth(voice), voice.config.sample_rate

    # other Hebrew voices use piper's own phonemizer, which is far better on vowelized text
    dicta = load_dicta() if lang == "he" else None

    def synth(chunk: str):
        if dicta is not None:
            chunk = dicta.add_diacritics(chunk)
        parts = [c.audio_int16_array for c in voice.synthesize(chunk)]
        if not parts:
            return np.zeros((1, 1), dtype=np.int16)
        return np.concatenate(parts).reshape(1, -1)

    return synth, voice.config.sample_rate
