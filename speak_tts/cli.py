"""Command-line entry point: ``speak [file]``."""

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

from . import __version__
from .audio import export
from .engines import ENGINES, choose_engine, load_engine
from .engines.chatterbox import DEFAULT_EXAGGERATION, DEFAULT_TEMPERATURE
from .player import SILENCE_SEC, Player
from .text import LANGS, detect_lang, prepare

EPILOG = """\
examples:
  speak notes.md                 play with the TUI (pause, seek, speed, progress)
  speak --lang he doc.txt        force the language
  speak --engine chatterbox f.md expressive GPU engine
  speak --out audio.mp3 notes.md save instead of playing
  echo "hello there" | speak     read stdin
  speak --clip                   read the clipboard

playback keys:
  SPACE pause/resume · ←/→ seek ±10s (whole document) · ↑/↓ speed ±0.25
  < > previous/next part · q quit

engines: kokoro for English and piper for Hebrew/Russian by default;
chatterbox when --voice/--temperature/--exaggeration are given.
"""


class InputError(Exception):
    """Input could not be read; the message is shown to the user."""


def playback_speed(value: str) -> float:
    speed = float(value)
    if not 0.25 <= speed <= 4.0:  # same range the ↑/↓ keys allow
        raise argparse.ArgumentTypeError("must be between 0.25 and 4")
    return speed


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="speak", description="Read markdown/text aloud with local TTS (EN/HE/RU).",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="markdown/text file (default: stdin)")
    ap.add_argument("--clip", action="store_true", help="read text from the clipboard")
    ap.add_argument("--lang", choices=LANGS + ["auto"], default="auto")
    ap.add_argument("--engine", choices=ENGINES + ["auto"], default="auto",
                    help="TTS engine (auto: kokoro for English, piper for he/ru, "
                         "or chatterbox when --voice/--temperature/--exaggeration are given)")
    ap.add_argument("--out", help="save instead of playing (.wav, or .mp3/.ogg/.flac/… via ffmpeg)")
    ap.add_argument("--voice", help="reference .wav for voice cloning (chatterbox)")
    ap.add_argument("--speed", type=playback_speed, default=1.0,
                    help="initial playback speed, 0.25–4 (default 1)")
    ap.add_argument("--temperature", type=float, default=None,
                    help=f"chatterbox sampling temperature (default {DEFAULT_TEMPERATURE}); "
                         "lower = fewer artifacts, flatter delivery")
    ap.add_argument("--exaggeration", type=float, default=None,
                    help=f"chatterbox emotion intensity (default {DEFAULT_EXAGGERATION}); "
                         "lower = calmer voice")
    ap.add_argument("--dry-run", action="store_true", help="print extracted text and exit")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return ap


def read_clipboard() -> str:
    if shutil.which("wl-paste"):
        cmd = ["wl-paste", "--no-newline"]
    elif shutil.which("xclip"):
        cmd = ["xclip", "-selection", "clipboard", "-o"]
    else:
        raise InputError("no clipboard tool found (wl-paste/xclip)")
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise InputError(f"could not read the clipboard ({cmd[0]}: {err or res.returncode})")
    return res.stdout.decode("utf-8", errors="replace")


def read_input(args) -> tuple[str, bool, str]:
    """Returns (text, is_markdown, display_name)."""
    if args.clip:
        return read_clipboard(), False, "clipboard"
    if args.file:
        try:
            with open(args.file, encoding="utf-8") as f:
                text = f.read()
        except (OSError, UnicodeDecodeError) as e:
            raise InputError(f"cannot read {args.file}: {getattr(e, 'strerror', None) or e}") from None
        return text, args.file.endswith((".md", ".markdown")), os.path.basename(args.file)
    return sys.stdin.read(), False, "stdin"


def main() -> int:
    try:
        return _main()
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


def _main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    if not args.file and not args.clip and sys.stdin.isatty():
        ap.print_usage(sys.stderr)  # nothing piped in: don't wait silently
        print("speak: give a file, pipe text in, or use --clip", file=sys.stderr)
        return 2
    try:
        text, is_md, name = read_input(args)
    except InputError as e:
        print(f"speak: {e}", file=sys.stderr)
        return 1

    chunks = prepare(text, is_md)
    if not chunks:
        print("speak: no readable text found", file=sys.stderr)
        return 1

    lang = args.lang if args.lang != "auto" else detect_lang(text)
    chatterbox_opts = bool(args.voice or args.temperature is not None
                           or args.exaggeration is not None)
    engine, notices = choose_engine(args.engine, lang, chatterbox_opts)
    for notice in notices:
        print(f"speak: {notice}", file=sys.stderr)
    print(f"speak: {len(chunks)} chunks, lang={lang}, engine={engine}", file=sys.stderr)

    if args.dry_run:
        print("\n---\n".join(chunks))
        return 0

    if not args.out and not shutil.which("mpv"):
        print("speak: mpv not found — install mpv, or use --out FILE", file=sys.stderr)
        return 1
    if args.out and not args.out.lower().endswith(".wav") and not shutil.which("ffmpeg"):
        print("speak: ffmpeg is needed to write non-.wav files — install it, or use --out FILE.wav",
              file=sys.stderr)
        return 1

    qc = {"fixes": 0}
    synth, sr = load_engine(engine, lang, qc, voice=args.voice, temperature=args.temperature,
                            exaggeration=args.exaggeration)
    silence = np.zeros((1, int(sr * SILENCE_SEC)), dtype=np.int16)

    if args.out:
        pieces = []
        for i, chunk in enumerate(chunks, 1):
            print(f"speak: generating {i}/{len(chunks)}", file=sys.stderr)
            pieces += [synth(chunk), silence]
        try:
            export(args.out, np.concatenate(pieces, axis=1), sr)
        except (OSError, subprocess.CalledProcessError) as e:
            print(f"speak: could not write {args.out}: {e}", file=sys.stderr)
            return 1
        if qc["fixes"]:
            print(f"speak: {qc['fixes']} chunks retried for artifacts", file=sys.stderr)
        print(f"speak: saved {args.out}", file=sys.stderr)
        return 0

    player = Player(name, lang, chunks, synth, sr, silence, args.speed, qc, engine=engine)
    return player.run()
