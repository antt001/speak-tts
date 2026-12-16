"""TTS engines and how one is picked.

Every engine module exposes ``make_synth(lang, ...) -> (synth, sample_rate)``,
where ``synth`` is a :data:`Synth`. Engines import their heavy dependencies
lazily, inside ``make_synth``, so only the engine in use gets loaded.
"""

from typing import Callable

import numpy as np

from .kokoro import LANGS as KOKORO_LANGS  # cheap: kokoro_onnx itself loads lazily

# text chunk -> mono int16 samples, shaped (1, n_samples)
Synth = Callable[[str], np.ndarray]

ENGINES = ["kokoro", "piper", "chatterbox"]


def choose_engine(requested: str, lang: str, chatterbox_opts: bool) -> tuple[str, list[str]]:
    """Resolve ``--engine`` (which may be "auto") to a concrete engine.

    ``chatterbox_opts`` says whether chatterbox-only options were given
    (--voice/--temperature/--exaggeration). Returns the engine and any notices
    to show the user.
    """
    notices = []
    if requested != "auto":
        engine = requested
    elif chatterbox_opts:
        engine = "chatterbox"
    else:
        engine = "kokoro" if lang in KOKORO_LANGS else "piper"
    if engine == "kokoro" and lang not in KOKORO_LANGS:
        notices.append(f"kokoro has no {lang} voice; using piper")
        engine = "piper"
    if engine != "chatterbox" and chatterbox_opts:
        notices.append("--voice/--temperature/--exaggeration are chatterbox-only; ignored")
    return engine, notices


def load_engine(engine: str, lang: str, qc: dict, voice: str | None = None,
                temperature: float | None = None,
                exaggeration: float | None = None) -> tuple[Synth, int]:
    """Load ``engine`` for ``lang``; returns (synth, sample_rate).

    ``qc`` is a shared counter dict; engines that retry bad output (chatterbox)
    increment ``qc["fixes"]`` so the TUI can show it.
    """
    if engine == "kokoro":
        from . import kokoro
        return kokoro.make_synth(lang)
    if engine == "piper":
        from . import piper
        return piper.make_synth(lang)
    if engine == "chatterbox":
        from . import chatterbox
        return chatterbox.make_synth(lang, qc, voice=voice, temperature=temperature,
                                     exaggeration=exaggeration)
    raise ValueError(f"unknown engine: {engine}")
