"""chatterbox: expressive multilingual GPU engine with voice cloning (optional extra)."""

import logging
import os
import sys
import warnings

import numpy as np

from .dicta import load_dicta

DEFAULT_TEMPERATURE = 0.6   # chatterbox only
DEFAULT_EXAGGERATION = 0.4  # chatterbox only


def make_synth(lang: str, qc: dict, voice: str | None = None,
               temperature: float | None = None, exaggeration: float | None = None):
    """Load Chatterbox multilingual; returns (synth, sample_rate)."""
    # keep the terminal clean for the TUI
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    warnings.filterwarnings("ignore")
    logging.getLogger("chatterbox").setLevel(logging.ERROR)

    # load the model from the local cache without network round-trips; the hub
    # is only contacted on first run when the model isn't downloaded yet
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    if os.path.isdir(os.path.join(hf_home, "hub", "models--ResembleAI--chatterbox", "snapshots")):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")

    try:
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    except ImportError:
        print("speak: the chatterbox engine is not installed — piper (the default) still works.\n"
              "  install it with: pip install 'speak-tts[chatterbox]'  (from a checkout: pip install '.[chatterbox]')",
              file=sys.stderr)
        raise SystemExit(1) from None

    if lang == "he":
        # chatterbox calls Dicta() argless, but dicta-onnx >=1.0 needs a model
        # path — pre-seed its tokenizer global so diacritization works
        dicta = load_dicta()
        if dicta is not None:
            from chatterbox.models.tokenizers import tokenizer as cb_tokenizer

            cb_tokenizer._dicta = dicta

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("speak: no CUDA GPU — chatterbox on CPU is much slower than realtime; "
              "the default piper engine is recommended", file=sys.stderr)
    print(f"speak: loading model on {device}…", file=sys.stderr)
    model = ChatterboxMultilingualTTS.from_pretrained(device=device)

    temperature = temperature if temperature is not None else DEFAULT_TEMPERATURE
    gen_kwargs = {
        "language_id": lang,
        "temperature": temperature,
        "exaggeration": exaggeration if exaggeration is not None else DEFAULT_EXAGGERATION,
    }
    if voice:
        gen_kwargs["audio_prompt_path"] = voice

    # the alignment analyzer warns when generation runs past the text (the
    # usual cause of gibberish/noise tails) — capture that as a retry signal
    tail_flag = {"hit": False}

    class _AlignHandler(logging.Handler):
        def emit(self, record):
            tail_flag["hit"] = True

    align_logger = logging.getLogger("chatterbox.models.t3.inference.alignment_stream_analyzer")
    align_logger.setLevel(logging.WARNING)
    align_logger.addHandler(_AlignHandler(logging.WARNING))
    align_logger.propagate = False

    def to_int16(wav):
        return (wav.clamp(-1, 1).numpy() * 32767.0).astype(np.int16)

    def synth(chunk: str):
        """Generate with quality control: reject overlong/underlong output and
        alignment-warned runs (hallucination signatures), retry colder."""
        candidates = []
        for attempt in range(3):
            torch.manual_seed(int.from_bytes(os.urandom(4), "little"))
            kwargs = dict(gen_kwargs)
            kwargs["temperature"] = max(temperature - 0.1 * attempt, 0.3)
            tail_flag["hit"] = False
            wav = model.generate(chunk, **kwargs).cpu()
            dur = wav.shape[1] / model.sr
            too_long = dur > max(3.0, len(chunk) * 0.16 + 1.0)
            too_short = dur < len(chunk) * 0.02
            suspect = too_long or too_short or (tail_flag["hit"] and dur > len(chunk) * 0.12)
            if not suspect:
                if attempt > 0:
                    qc["fixes"] += 1
                return to_int16(wav)
            candidates.append((dur, wav))
        # nothing passed: least-duration candidate is least likely to contain
        # a hallucinated tail
        qc["fixes"] += 1
        return to_int16(min(candidates, key=lambda c: c[0])[1])

    return synth, model.sr
