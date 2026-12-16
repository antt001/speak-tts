# speak

Local, offline TTS CLI — reads markdown/text aloud in English, Hebrew, and
Russian, with a streaming playback TUI (pause, global seek, speed, progress).
No cloud, no API keys; everything runs on your machine.

Three engines:

| | **kokoro** (default, English) | **piper** (default, Hebrew/Russian) | **chatterbox** (optional) |
|---|---|---|---|
| Model | [Kokoro-82M](https://github.com/thewh1teagle/kokoro-onnx) (Apache-2.0, ~310MB) | [piper voices](https://huggingface.co/rhasspy/piper-voices) (VITS, ~60–80MB/voice) | [Chatterbox multilingual](https://huggingface.co/ResembleAI/chatterbox) (MIT, ~0.5B) |
| Hardware | any CPU | any CPU | CUDA GPU (runs on CPU, but much slower than realtime) |
| Startup | ~2s | ~1s | ~30–60s |
| Speed | ~5× realtime (Ryzen 7 5800X) | 10–50× realtime | ~1–2× realtime on an RTX 3060 |
| Artifacts | none (deterministic) | none (deterministic) | occasional hallucinations (QC retries built in) |
| Voice | natural; `af_heart` by default | fixed per language, flatter prosody | expressive, `--voice` cloning, emotion controls |

`--engine auto` (the default) picks kokoro for English and piper for Hebrew
and Russian (kokoro has no voices for those), unless `--voice`, `--temperature`,
or `--exaggeration` is given — those are chatterbox-only and switch the engine
automatically.

## Install

Requires Python ≥3.12, Linux, and [mpv](https://mpv.io) for playback
(`--out` works without it; non-`.wav` output needs ffmpeg). From a checkout:

```sh
pip install .                 # kokoro + piper engines — CPU, no GPU needed
pip install '.[chatterbox]'   # + the expressive GPU engine (pulls in torch)
```

(or `pipx install .` for an isolated install of the base engine.)

That's it — the Kokoro model (~340MB, English), piper voices (~60–80MB per
language) and the Hebrew pronunciation model (~20MB) are downloaded automatically on first use and cached under `~/.local/share/`.
After that, speak runs fully offline.

## Usage

```sh
speak notes.md                 # playback starts within ~1–2s
speak --engine chatterbox f.md # expressive GPU engine
speak --lang he doc.txt        # force language (default: auto-detect en/he/ru)
speak --out audio.mp3 notes.md # save instead of playing (.wav, or any format via ffmpeg)
speak --voice ref.wav file.md  # clone a voice (implies chatterbox)
speak --speed 1.5 notes.md     # start at faster playback speed
echo "hello" | speak           # read stdin (any command output)
speak --clip                   # read the clipboard (wl-paste/xclip)
speak --dry-run notes.md       # show extracted text without generating
```

Markdown is stripped for listening: code blocks become "code block skipped",
links read as their text, tables/bullets/headers are flattened.

## Playback TUI

speak draws its own 4-line TUI; mpv runs headless underneath as the audio
engine (driven over its IPC socket).

```
 ♪ notes.md · en · kokoro · 1.25× · ▶ playing · part 3/7+
 ███████████▒▒▒▒▒▒░░░░░░░░░░░░░░░ 04:12/~12:30
 buffer: 5 parts / 07:40 ready · generating 62% (12.3× realtime)
 SPACE pause · ←/→ ±10s · ↑/↓ speed · </> part · q quit
```

- The progress bar covers the **whole document**: `█` played, `▒` buffered
  ahead, `░` not yet generated; the total duration is estimated from
  generation speed until it's exact.
- `←`/`→` seek ±10 s **globally** — seeks cross part boundaries.
- Generation runs ahead continuously; parts double in size (tiny first part
  for a fast start, up to 45 s later) so playback never outruns the buffer.
- **Seeking past the buffered edge jumps generation to the seek target**
  (status `⏭ jumping`) instead of waiting for everything in between — rapid
  skips compound and land within one chunk. Skipped regions are backfilled
  afterwards; seeking back into one jumps there too. (Mostly with
  chatterbox, which is only somewhat faster than realtime; piper outruns playback
  so far that jumps rarely surface.)

| Key | Action |
|---|---|
| `SPACE` | pause / resume |
| `←` / `→` | seek −10 s / +10 s (whole document) |
| `↑` / `↓` (or `]` / `[`) | speed ±0.25 |
| `<` / `>` (or `,` / `.`) | previous / next part |
| `q` | quit (stops generation too) |

Quitting mid-listen cancels the remaining generation and cleans up temp files.

## Voices & languages

English uses Kokoro's `af_heart` voice, stored in `$XDG_DATA_HOME/speak/kokoro`.
Pick another with `SPEAK_KOKORO_VOICE=bf_emma speak notes.md` (`a…` voices are
American, `b…` British; an invalid name lists the options), or use piper for
English with `--engine piper`.

Default piper voices: `en_US-lessac-medium`, `he_IL-noa-medium`,
`ru_RU-irina-medium`, stored in `$XDG_DATA_HOME/piper/voices` (shared with
other piper setups, e.g. speech-dispatcher). Pick different ones from the
[voice catalog](https://rhasspy.github.io/piper-samples/):

```sh
SPEAK_PIPER_VOICE_EN=en_GB-alba-medium speak notes.md   # name (auto-downloaded)
SPEAK_PIPER_VOICE_EN=~/voices/custom.onnx speak notes.md # or a path
```

`SPEAK_VOICE_DIR` overrides the voices directory. Language auto-detection is
script-based (Hebrew/Cyrillic/Latin character counts).

**Hebrew** is read by [Noa](https://huggingface.co/thewh1teagle/piper-he-noa), a piper voice, with
[Renikud](https://huggingface.co/renikud/renikud) working out the pronunciation
from plain Hebrew. Numbers are written out as Hebrew words, and English words and
file names are read by the same voice (`server.mjs` → "server dot M J S").
Numbers always use the feminine counting forms ("חמש קבצים"), and Renikud gets an
occasional word wrong.

Other Hebrew voices still work (`SPEAK_PIPER_VOICE_HE=he_IL-saspeech-medium`),
but skip English words and numbers. They and chatterbox read Hebrew better with
vowel marks added by [dicta](https://github.com/thewh1teagle/dicta-onnx) (a ~300MB
model, downloaded on first use; set `DICTA_MODEL` to use an existing file).
`dicta-onnx` pins an older onnxruntime than Renikud needs, so install it without
its pins — pip then reports a conflict, but it works with current onnxruntime:

```sh
pip install tokenizers
pip install --no-deps 'dicta-onnx>=1.0.9'
```

**Russian** rarely-ambiguous word stress may be off (no stress dictionary).

## Chatterbox artifact control

Chatterbox occasionally hallucinates (background noises, yelling, gibberish
tails — usually when generation runs past the end of the text). speak fights
this on three levels (piper needs none of this — it's deterministic):

1. **Calmer defaults**: `temperature 0.6`, `exaggeration 0.4` (model defaults
   are 0.8/0.5). Tune with `--temperature` / `--exaggeration` — higher is
   livelier but riskier.
2. **Text hygiene**: emoji/symbols stripped, stacked punctuation collapsed
   (`!!!` reliably causes yelling), tiny chunks merged into neighbors.
   (Also applied under piper — it keeps the input clean either way.)
3. **QC with retries**: every chunk's audio is checked against expected
   duration and the model's own alignment warnings; suspect chunks regenerate
   up to 2× at lower temperature (TUI shows `N retried`). If all attempts look
   bad, the shortest is used — hallucinations add audio, so shortest is safest.

The chatterbox extra pins `setuptools<81`: newer versions drop
`pkg_resources`, which breaks `resemble-perth` (chatterbox's audio
watermarker) with `TypeError: 'NoneType' object is not callable` at load.
Model weights cache under `HF_HOME`.

## Development

```sh
pip install -e '.[dev]'
pytest           # no models or audio device needed
ruff check .
```

Layout (`speak_tts/`):

| Module | Does |
|---|---|
| `cli.py` | argument parsing, reading input, wiring the rest together |
| `text.py` | markdown stripping, normalization, chunking, language detection |
| `hebrew.py` | Hebrew to phonemes: numbers, English words, vowel marks |
| `engines/` | `kokoro.py`, `piper.py`, `chatterbox.py` (+ `dicta.py`, optional vowel marks for Hebrew); `choose_engine()` / `load_engine()` in `__init__.py` |
| `player.py` | streaming player: generator thread, document timeline, global seek, TUI |
| `mpv.py` | JSON IPC client for the headless mpv that plays the audio |
| `audio.py`, `download.py` | WAV/ffmpeg export; model downloads |

An engine is a module with `make_synth(lang, ...) -> (synth, sample_rate)`,
where `synth(text)` returns mono int16 samples shaped `(1, n)`. Player logic
is tested against a fake mpv (`tests/test_player.py`).

`examples/` has small text fixtures in all three languages
(`speak examples/he.txt`).

## License

MIT. Note the licenses of what it runs on:

- **kokoro**: [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) is MIT and the
  Kokoro-82M model and voices are Apache-2.0, but its phonemizer
  (`phonemizer-fork`, using espeak-ng) is GPL-3.0.
- **piper**: [piper1-gpl](https://github.com/OHF-Voice/piper1-gpl) is GPL-3.0
  (installed from PyPI as `piper-tts`).
- **Noa** (Hebrew voice) and **Renikud** (model and package) are CC BY 4.0, by thewh1teagle and Renikud.
- **chatterbox** (optional) is MIT.
