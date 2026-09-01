#!/usr/bin/env python
"""speak — read markdown/text aloud with local TTS (EN/HE/RU).

Two engines: piper (default — instant start, CPU, deterministic) and
chatterbox (expressive, voice cloning, GPU; used automatically when
--voice/--temperature/--exaggeration are given).

Usage:
  speak notes.md                 # play with TUI (pause, seek, speed, progress)
  speak --lang he doc.txt        # force language
  speak --engine chatterbox f.md # expressive GPU engine
  speak --out audio.mp3 notes.md # save instead of playing
  echo "hello there" | speak     # read stdin

Playback controls:
  SPACE pause/resume · LEFT/RIGHT seek ±10s (whole document) · UP/DOWN speed ±0.25
  < > previous/next part · q quit

Seeking past the buffered edge jumps generation to the seek target instead of
waiting for everything in between; skipped chunks are backfilled afterwards.
"""

import argparse
import json
import logging
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
import types
import warnings
import wave

import numpy as np

LANGS = ["en", "he", "ru"]
MAX_CHUNK = 280       # chars per model call (quality degrades beyond this)
GROUP_SEC = 45        # steady-state part length
SILENCE_SEC = 0.25
SEEK_STEP = 10.0
SPEED_STEP = 0.25
DEFAULT_RATE = 0.065  # sec of speech per char, until measured
DEFAULT_TEMPERATURE = 0.6   # chatterbox only
DEFAULT_EXAGGERATION = 0.4  # chatterbox only
DATA_HOME = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
DICTA_MODEL_DEFAULT = os.path.join(DATA_HOME, "speak", "dicta-1.0.int8.onnx")
DICTA_MODEL_URL = ("https://github.com/thewh1teagle/dicta-onnx/releases/download/"
                   "model-files-v1.0/dicta-1.0.int8.onnx")
PIPER_VOICE_DIR = os.environ.get("SPEAK_VOICE_DIR", os.path.join(DATA_HOME, "piper", "voices"))
PIPER_VOICES = {  # override per-language with SPEAK_PIPER_VOICE_<LANG> (name or path)
    "en": "en_US-lessac-medium",
    "he": "he_IL-saspeech-medium",
    "ru": "ru_RU-irina-medium",
}
TUI_LINES = 4


def strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " Code block skipped. ", text, flags=re.DOTALL)
    text = re.sub(r"^( {4}|\t).*$", "", text, flags=re.MULTILINE)  # indented code
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # images -> alt
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links -> text
    text = re.sub(r"<[^>]+>", " ", text)  # html tags
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullets
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*>+\s?", "", text, flags=re.MULTILINE)  # blockquotes
    text = re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)  # hr
    text = re.sub(r"^\s*\|?[-:| ]+\|[-:| ]*$", "", text, flags=re.MULTILINE)  # table rules
    text = text.replace("|", " , ")
    text = re.sub(r"(\*\*|__|\*|_|~~)(.+?)\1", r"\2", text)
    text = re.sub(r"https?://\S+", " link ", text)
    return text


def normalize_text(text: str) -> str:
    """Remove TTS trigger material: emoji/symbols the model turns into noises,
    and stacked punctuation ("!!!", "?!") that reliably causes yelling."""
    text = re.sub(r"[^\w\s.,!?;:()\[\]'\"«»„“”׳״%°$€₪&+=/@#*—–…-]", " ", text)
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
        while len(s) > max_len:  # oversized sentence: split on commas/spaces
            cut = s.rfind(",", 0, max_len)
            if cut < max_len // 2:
                cut = s.rfind(" ", 0, max_len)
            if cut <= 0:
                cut = max_len
            chunks.append((cur + " " + s[:cut + 1]).strip() if cur else s[:cut + 1].strip())
            cur, s = "", s[cut + 1:].strip()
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


def save_wav(path: str, samples: np.ndarray, sr: int):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(samples, dtype="<i2").tobytes())


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    if sec >= 3600:
        return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
    return f"{sec // 60:02d}:{sec % 60:02d}"


class MpvIPC:
    """Minimal thread-safe JSON IPC client for a running mpv --input-ipc-server."""

    def __init__(self, sock_path: str, proc: subprocess.Popen, timeout: float = 15.0):
        self.sock = socket.socket(socket.AF_UNIX)
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.sock.connect(sock_path)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("mpv IPC socket did not appear")
                time.sleep(0.1)
        self.sock.settimeout(5.0)  # a wedged mpv must raise, not hang the UI
        self.buf = b""
        self.rid = 0
        self.lock = threading.Lock()

    def cmd(self, *args):
        with self.lock:
            self.rid += 1
            payload = json.dumps({"command": list(args), "request_id": self.rid})
            self.sock.sendall(payload.encode() + b"\n")
            while True:
                while b"\n" not in self.buf:
                    data = self.sock.recv(4096)
                    if not data:
                        raise ConnectionResetError("mpv closed IPC")
                    self.buf += data
                line, self.buf = self.buf.split(b"\n", 1)
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("request_id") == self.rid:  # skip async event messages
                    return obj.get("data")

    def get(self, prop: str):
        try:
            return self.cmd("get_property", prop)
        except (TimeoutError, socket.timeout):
            return None
        except Exception:
            return None


class GenState:
    """Shared state between the generator thread and the TUI."""

    def __init__(self, total_chars: int):
        self.lock = threading.Lock()
        # parts in playlist (append) order; chunk range [c0, c1] is contiguous
        self.parts: list[dict] = []  # {path, dur, c0, c1}
        self.done = False
        self.error: str | None = None
        self.sec_done = 0.0
        self.chars_done = 0
        self.total_chars = total_chars
        self.gen_t0: float | None = None
        self.pending_sec = 0.0     # synthesized but not yet flushed
        self.next_target = 0.0
        self.jump_chunk: int | None = None  # generator: switch to this chunk next
        self.jump_pending = False           # a jump was requested, part not ready yet
        self.jump_wait = False              # playback is paused waiting for the jump part
        self.pending_pos: float | None = None  # virtual doc position of the pending jump

    def snapshot(self):
        with self.lock:
            ns = types.SimpleNamespace(**{k: v for k, v in self.__dict__.items() if k != "lock"})
            ns.parts = [dict(p) for p in self.parts]
            return ns


def part_target_sec(flushed_sec: float) -> float:
    """Adaptive part sizing: target half of everything flushed so far (capped
    at GROUP_SEC). Parts overshoot the target by up to one chunk, so the /2
    keeps generation ahead of playback even right after the tiny first part."""
    if flushed_sec == 0.0:
        return 0.0  # flush after the very first chunk: fastest start
    return min(flushed_sec / 2, GROUP_SEC)


class Player:
    def __init__(self, name: str, lang: str, chunks: list[str], synth, sr: int,
                 silence, speed: float, qc: dict | None = None, engine: str = ""):
        self.qc = qc or {"fixes": 0}
        self.name = name
        self.lang = lang
        self.engine = engine
        self.chunks = chunks
        self.chunk_chars = [len(c) for c in chunks]
        self.synth = synth
        self.sr = sr
        self.silence = silence
        self.speed = speed
        self.state = GenState(sum(self.chunk_chars))
        self.stop = threading.Event()
        self.tmpdir = tempfile.mkdtemp(prefix="speak-")
        self.last_idx = 0       # last real playlist position (mpv reports -1 while idle)
        self.prev_idx = None    # for detecting playlist auto-advance in the tick
        self.expect_idx = None  # playlist switch we initiated ourselves

    # --- document timeline ----------------------------------------------------
    #
    # The document axis mixes real durations (generated parts) with estimates
    # (holes, sized by chars * measured sec/char). Segments are doc-ordered:
    # (t0, t1, playlist_idx | None, c0, c1); playlist_idx None means a hole.

    def rate(self, s) -> float:
        return (s.sec_done / s.chars_done) if s.chars_done else DEFAULT_RATE

    def timeline(self, s):
        rate = self.rate(s)
        by_doc = sorted(range(len(s.parts)), key=lambda i: s.parts[i]["c0"])
        segs, t, c = [], 0.0, 0
        for i in by_doc:
            p = s.parts[i]
            if c < p["c0"]:  # hole before this part
                est = sum(self.chunk_chars[c:p["c0"]]) * rate
                segs.append((t, t + est, None, c, p["c0"] - 1))
                t += est
            segs.append((t, t + p["dur"], i, p["c0"], p["c1"]))
            t += p["dur"]
            c = p["c1"] + 1
        n = len(self.chunks)
        if c < n:
            est = sum(self.chunk_chars[c:n]) * rate
            segs.append((t, t + est, None, c, n - 1))
            t += est
        return segs, t

    def global_pos(self, ipc: MpvIPC, s):
        segs, total = self.timeline(s)
        idx = ipc.get("playlist-pos")
        tp = ipc.get("time-pos") or 0.0
        if idx is None or idx < 0:
            idx = None
        else:
            self.last_idx = idx
        use = idx if idx is not None else (self.last_idx if s.parts else None)
        for t0, t1, pidx, _, _ in segs:
            if pidx == use:
                return idx, min(t0 + tp, t1), segs, total
        return idx, 0.0, segs, total

    # --- generator thread -------------------------------------------------------

    def generate(self, ipc: MpvIPC):
        n = len(self.chunks)
        generated = [False] * n
        cur = 0
        buf, buf_sec, buf_c0, buf_c1, flushed_sec = [], 0.0, 0, 0, 0.0
        switch_on_flush = False

        def next_ungenerated(start: int) -> int | None:
            for i in list(range(start, n)) + list(range(0, start)):
                if not generated[i]:
                    return i
            return None

        def flush(c1: int, switch: bool):
            nonlocal buf, buf_sec, buf_c0, flushed_sec
            if not buf:
                return
            idx = len(self.state.snapshot().parts)
            path = os.path.join(self.tmpdir, f"part-{idx + 1:03d}.wav")
            save_wav(path, np.concatenate(buf, axis=1), self.sr)
            with self.state.lock:
                self.state.parts.append({"path": path, "dur": buf_sec, "c0": buf_c0, "c1": c1})
                self.state.pending_sec = 0.0
                if switch:
                    switch = self.state.jump_pending  # a later seek may have cancelled it
                if switch:
                    self.state.jump_pending = False
                    self.state.pending_pos = None
                    unpause = self.state.jump_wait
                    self.state.jump_wait = False
            ipc.cmd("loadfile", path, "append-play")
            if switch:
                self.expect_idx = idx
                ipc.cmd("set_property", "playlist-pos", idx)
                if unpause:
                    ipc.cmd("set_property", "pause", False)
            flushed_sec += buf_sec
            buf, buf_sec = [], 0.0

        try:
            while not self.stop.is_set():
                with self.state.lock:
                    jump = self.state.jump_chunk
                    self.state.jump_chunk = None
                if jump is not None:
                    flush(buf_c1, switch=False)  # close the pre-jump partial part
                    target = jump if not generated[jump] else next_ungenerated(jump)
                    if target is not None:
                        cur = target
                        switch_on_flush = True
                    else:  # raced with generation finishing that chunk
                        with self.state.lock:
                            self.state.jump_pending = False
                if cur is None or generated[cur]:
                    cur = next_ungenerated(cur if cur is not None else 0)
                    if cur is None:
                        break  # everything generated
                if not buf:
                    buf_c0 = cur
                wav = self.synth(self.chunks[cur])
                dur = wav.shape[1] / self.sr + SILENCE_SEC
                generated[cur] = True
                buf += [wav, self.silence]
                buf_sec += dur
                buf_c1 = cur
                target_sec = part_target_sec(flushed_sec)
                with self.state.lock:
                    self.state.sec_done += dur
                    self.state.chars_done += self.chunk_chars[cur]
                    self.state.pending_sec = buf_sec
                    self.state.next_target = target_sec
                # flush when: jump part must go out now, target size reached, or
                # the contiguous run ends (next chunk already generated / doc end)
                run_ends = cur + 1 >= n or generated[cur + 1]
                if switch_on_flush or buf_sec >= target_sec or run_ends:
                    flush(cur, switch=switch_on_flush)
                    switch_on_flush = False
                cur = cur + 1 if cur + 1 < n else None
            if buf and not self.stop.is_set():
                flush(buf_c1, switch=False)
            with self.state.lock:
                self.state.done = all(generated)
                self.state.jump_pending = False
        except Exception as e:  # noqa: BLE001 — surface any generator failure in the TUI
            if not self.stop.is_set():
                with self.state.lock:
                    self.state.error = f"{type(e).__name__}: {e}"

    # --- playback control ---------------------------------------------------------

    def seek_global(self, ipc: MpvIPC, delta: float):
        s = self.state.snapshot()
        if not s.parts:
            return
        idx, gpos, segs, total = self.global_pos(ipc, s)
        # consecutive seeks while a jump is in flight compound from the jump
        # target, not from the (stale) actual playback position
        base = s.pending_pos if (s.jump_pending and s.pending_pos is not None) else gpos
        target = min(max(base + delta, 0.0), max(total - 0.2, 0.0))
        seg = next((g for g in segs if g[0] <= target < g[1]), segs[-1])
        t0, t1, pidx, c0, c1 = seg
        if pidx is None:
            # hole: jump generation there; playback continues until the part lands
            rate = self.rate(s)
            chunk, acc = c0, t0
            while chunk < c1 and acc + self.chunk_chars[chunk] * rate < target:
                acc += self.chunk_chars[chunk] * rate
                chunk += 1
            with self.state.lock:
                self.state.jump_chunk = chunk
                self.state.jump_pending = True
                self.state.pending_pos = target
            return
        if s.jump_pending:  # this seek resolved into buffered audio: cancel the jump
            with self.state.lock:
                self.state.jump_chunk = None
                self.state.jump_pending = False
                self.state.pending_pos = None
        if pidx == idx:
            ipc.cmd("seek", target - t0, "absolute")
            return
        was_paused = bool(ipc.get("pause"))
        ipc.cmd("set_property", "pause", True)
        self.expect_idx = pidx
        ipc.cmd("set_property", "playlist-pos", pidx)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:  # wait for the new file to load
            if ipc.get("playlist-pos") == pidx and ipc.get("duration"):
                break
            time.sleep(0.05)
        ipc.cmd("seek", target - t0, "absolute")
        ipc.cmd("set_property", "pause", was_paused)

    def step_part(self, ipc: MpvIPC, delta: int):
        parts = self.state.snapshot().parts
        if not parts:
            return
        idx = ipc.get("playlist-pos")
        if idx is None or idx < 0:
            idx = self.last_idx
        new = min(max(idx + delta, 0), len(parts) - 1)
        self.expect_idx = new
        ipc.cmd("set_property", "playlist-pos", new)

    def tick_playlist(self, ipc: MpvIPC) -> bool:
        """Keep auto-advance in document order despite backfill parts in the
        playlist. Returns False when the document has been played to the end."""
        s = self.state.snapshot()
        parts = s.parts
        cur = ipc.get("playlist-pos")
        if cur is None or cur < 0 or not parts or cur >= len(parts):
            return True
        if self.prev_idx is None or cur == self.prev_idx:
            self.prev_idx = cur
            return True
        if self.expect_idx is not None and cur == self.expect_idx:
            self.expect_idx = None
            self.prev_idx = cur
            return True
        # playlist advanced on its own: enforce document order
        prev = parts[self.prev_idx] if self.prev_idx < len(parts) else None
        if prev and prev["c1"] == len(self.chunks) - 1:
            return False  # finished the last chunk of the document
        if prev and parts[cur]["c0"] != prev["c1"] + 1:
            succ = next((i for i, p in enumerate(parts) if p["c0"] == prev["c1"] + 1), None)
            if succ is not None:
                self.expect_idx = succ
                ipc.cmd("set_property", "playlist-pos", succ)
                self.prev_idx = succ
                return True
            # successor not generated yet: pause here until the jump part lands
            with self.state.lock:
                if not self.state.jump_pending:
                    self.state.jump_chunk = prev["c1"] + 1
                    self.state.jump_pending = True
                self.state.jump_wait = True
            ipc.cmd("set_property", "pause", True)
            return True
        self.prev_idx = cur
        return True

    def handle_keys(self, ipc: MpvIPC, data: bytes) -> bool:
        """Split a raw tty read into key sequences; False when the user quits."""
        while data:
            if data[:1] == b"\x1b" and len(data) >= 3 and data[1:2] == b"[":
                key, data = data[:3], data[3:]
            else:
                key, data = data[:1], data[1:]
            if not self.handle_key(ipc, key):
                return False
        return True

    def handle_key(self, ipc: MpvIPC, key: bytes) -> bool:
        """Returns False when the user quits."""
        if key in (b"q", b"\x03"):
            return False
        if key == b" ":
            ipc.cmd("cycle", "pause")
        elif key == b"\x1b[C":
            self.seek_global(ipc, SEEK_STEP)
        elif key == b"\x1b[D":
            self.seek_global(ipc, -SEEK_STEP)
        elif key in (b"\x1b[A", b"]"):
            self.speed = min(self.speed + SPEED_STEP, 4.0)
            ipc.cmd("set_property", "speed", self.speed)
        elif key in (b"\x1b[B", b"["):
            self.speed = max(self.speed - SPEED_STEP, 0.25)
            ipc.cmd("set_property", "speed", self.speed)
        elif key in (b">", b"."):
            self.step_part(ipc, 1)
        elif key in (b"<", b","):
            self.step_part(ipc, -1)
        return True

    # --- TUI ------------------------------------------------------------------------

    def draw(self, ipc: MpvIPC, first: bool):
        s = self.state.snapshot()
        parts = s.parts
        cols = shutil.get_terminal_size().columns
        idx, gpos, segs, total = self.global_pos(ipc, s)
        paused = bool(ipc.get("pause"))
        idle = bool(ipc.get("idle-active"))
        gen_elapsed = (time.monotonic() - s.gen_t0) if s.gen_t0 else 0.0
        rt = (s.sec_done / gen_elapsed) if gen_elapsed > 0 else 0.0

        chunk_eta = (self.rate(s) * (s.total_chars / max(len(self.chunks), 1)) / rt) if rt else 0.0
        if s.jump_pending:
            status = f"⏭ jumping ~{max(chunk_eta, 2.0):.0f}s" if rt else "⏭ jumping"
        elif (idle or s.jump_wait) and not s.done:
            eta = (max(s.next_target - s.pending_sec, 2.0) / rt) if rt > 0 else 0.0
            status = f"⏳ buffering ~{eta:.0f}s" if eta else "⏳ buffering"
        elif idle and s.done:
            status = "✔ finished"
        elif paused:
            status = "⏸ paused"
        else:
            status = "▶ playing"
        disp_idx = idx if idx is not None else min(self.last_idx, max(len(parts) - 1, 0))
        part_disp = f"{disp_idx + 1}/{len(parts)}{'' if s.done else '+'}" if parts else "–"
        line1 = f" ♪ {self.name} · {self.lang} · {self.engine} · {self.speed:g}× · {status} · part {part_disp}"

        width = max(cols - 20, 10)
        bar = []
        for cell in range(width):
            t = (cell + 0.5) / width * max(total, 0.001)
            if t <= gpos:
                bar.append("█")
            else:
                seg = next((g for g in segs if g[0] <= t < g[1]), None)
                bar.append("▒" if seg and seg[2] is not None else "░")
        pct_known = s.done
        total_lbl = fmt_time(total) if pct_known else f"~{fmt_time(total)}"
        line2 = f" {''.join(bar)} {fmt_time(gpos)}/{total_lbl}"

        if s.error:
            line3 = f" generation error: {s.error}"
        elif s.done:
            line3 = f" buffer: complete — {len(parts)} parts, {fmt_time(sum(p['dur'] for p in parts))}"
        else:
            pct = 100 * s.chars_done // s.total_chars if s.total_chars else 0
            buffered = sum(p["dur"] for p in parts)
            fixes = f" · {self.qc['fixes']} retried" if self.qc["fixes"] else ""
            line3 = (f" buffer: {len(parts)} parts / {fmt_time(buffered)} ready · "
                     f"generating {pct}% ({rt:.1f}× realtime){fixes}")
        line4 = " SPACE pause · ←/→ ±10s · ↑/↓ speed · </> part · q quit"

        out = "" if first else f"\x1b[{TUI_LINES - 1}A\r"
        lines = [line1, line2, line3, line4]
        out += "\n".join(f"{l[:cols]}\x1b[K" for l in lines)
        sys.stderr.write(out)
        sys.stderr.flush()

    def run(self) -> int:
        sock_path = os.path.join(self.tmpdir, "mpv.sock")
        proc = subprocess.Popen(
            ["mpv", "--no-video", "--no-terminal", "--idle=yes", "--gapless-audio=yes",
             f"--input-ipc-server={sock_path}", f"--speed={self.speed}"],
            stdin=subprocess.DEVNULL,
        )
        rc = 0
        gen_thread = None
        tty_fd, tty_saved = None, None
        try:
            ipc = MpvIPC(sock_path, proc)
            with self.state.lock:
                self.state.gen_t0 = time.monotonic()
            gen_thread = threading.Thread(target=self.generate, args=(ipc,), daemon=True)
            gen_thread.start()

            try:
                tty_fd = os.open("/dev/tty", os.O_RDONLY)
                tty_saved = termios.tcgetattr(tty_fd)
                tty.setcbreak(tty_fd)
            except OSError:
                tty_fd = None  # no terminal: play without keyboard controls

            interactive = sys.stderr.isatty()
            if interactive:
                sys.stderr.write("\x1b[?25l")  # hide cursor
            first = True
            last_plain = 0.0
            while proc.poll() is None:
                if tty_fd is not None:
                    r, _, _ = select.select([tty_fd], [], [], 0.15)
                    if r:
                        data = os.read(tty_fd, 64)
                        if not self.handle_keys(ipc, data):
                            break
                else:
                    time.sleep(0.15)
                s = self.state.snapshot()
                if s.error and not s.parts:
                    print(f"\nspeak: generation failed: {s.error}", file=sys.stderr)
                    rc = 1
                    break
                if not self.tick_playlist(ipc):
                    break  # document played to the end
                if s.done and bool(ipc.get("idle-active")):
                    break  # played everything (no backfill parts pending)
                if interactive:
                    self.draw(ipc, first)
                    first = False
                elif time.monotonic() - last_plain > 5:
                    _, gpos, _, _ = self.global_pos(ipc, s)
                    print(f"speak: {fmt_time(gpos)} · {len(s.parts)} parts buffered", file=sys.stderr)
                    last_plain = time.monotonic()
        except KeyboardInterrupt:
            rc = 130
        except (BrokenPipeError, ConnectionResetError, RuntimeError, OSError):
            pass  # mpv went away — treat as end of session
        finally:
            self.stop.set()
            if tty_fd is not None and tty_saved is not None:
                termios.tcsetattr(tty_fd, termios.TCSADRAIN, tty_saved)
                os.close(tty_fd)
            if sys.stderr.isatty():
                sys.stderr.write("\x1b[?25h\n")
                sys.stderr.flush()
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            if gen_thread is not None:
                gen_thread.join(timeout=2.0)
            shutil.rmtree(self.tmpdir, ignore_errors=True)
        return rc


def _download(url: str, dest: str, label: str):
    import urllib.request

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"speak: downloading {label}\n  → {dest}", file=sys.stderr)
    tmp = dest + ".part"
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load_dicta():
    """Load the dicta diacritizer; the model is fetched on first Hebrew use."""
    dicta_model = os.path.expanduser(os.environ.get("DICTA_MODEL", DICTA_MODEL_DEFAULT))
    if not os.path.exists(dicta_model):
        if dicta_model != DICTA_MODEL_DEFAULT:  # custom path: never download over it
            print(f"speak: dicta model not found at {dicta_model}; Hebrew nikud skipped", file=sys.stderr)
            return None
        try:
            _download(DICTA_MODEL_URL, dicta_model, "dicta Hebrew diacritics model (~300MB, one-time)")
        except OSError as e:
            print(f"speak: dicta download failed ({e}); Hebrew nikud skipped", file=sys.stderr)
            return None
    from dicta_onnx import Dicta

    return Dicta(dicta_model)


def make_piper_synth(lang: str):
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
            raise SystemExit(1)
    voice = PiperVoice.load(path)

    # piper's Hebrew phonemization is far better on vowelized text
    dicta = _load_dicta() if lang == "he" else None

    def synth(chunk: str):
        if dicta is not None:
            chunk = dicta.add_diacritics(chunk)
        parts = [c.audio_int16_array for c in voice.synthesize(chunk)]
        if not parts:
            return np.zeros((1, 1), dtype=np.int16)
        return np.concatenate(parts).reshape(1, -1)

    return synth, voice.config.sample_rate


def make_chatterbox_synth(args, lang: str, qc: dict):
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
        raise SystemExit(1)

    if lang == "he":
        # chatterbox calls Dicta() argless, but dicta-onnx >=1.0 needs a model
        # path — pre-seed its tokenizer global so diacritization works
        dicta = _load_dicta()
        if dicta is not None:
            from chatterbox.models.tokenizers import tokenizer as cb_tokenizer

            cb_tokenizer._dicta = dicta

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("speak: no CUDA GPU — chatterbox on CPU is much slower than realtime; "
              "the default piper engine is recommended", file=sys.stderr)
    print(f"speak: loading model on {device}…", file=sys.stderr)
    model = ChatterboxMultilingualTTS.from_pretrained(device=device)

    temperature = args.temperature if args.temperature is not None else DEFAULT_TEMPERATURE
    gen_kwargs = {
        "language_id": lang,
        "temperature": temperature,
        "exaggeration": args.exaggeration if args.exaggeration is not None else DEFAULT_EXAGGERATION,
    }
    if args.voice:
        gen_kwargs["audio_prompt_path"] = args.voice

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


def main() -> int:
    ap = argparse.ArgumentParser(prog="speak", description=__doc__.splitlines()[0])
    ap.add_argument("file", nargs="?", help="markdown/text file (default: stdin)")
    ap.add_argument("--clip", action="store_true", help="read text from the clipboard")
    ap.add_argument("--lang", choices=LANGS + ["auto"], default="auto")
    ap.add_argument("--engine", choices=["piper", "chatterbox", "auto"], default="auto",
                    help="TTS engine (auto: piper, or chatterbox when "
                         "--voice/--temperature/--exaggeration are given)")
    ap.add_argument("--out", help="save to .wav/.mp3 instead of playing")
    ap.add_argument("--voice", help="reference .wav for voice cloning (chatterbox)")
    ap.add_argument("--speed", type=float, default=1.0, help="initial playback speed")
    ap.add_argument("--temperature", type=float, default=None,
                    help=f"chatterbox sampling temperature (default {DEFAULT_TEMPERATURE}); "
                         "lower = fewer artifacts, flatter delivery")
    ap.add_argument("--exaggeration", type=float, default=None,
                    help=f"chatterbox emotion intensity (default {DEFAULT_EXAGGERATION}); "
                         "lower = calmer voice")
    ap.add_argument("--dry-run", action="store_true", help="print extracted text and exit")
    args = ap.parse_args()

    if args.clip:
        clip_cmd = None
        if shutil.which("wl-paste"):
            clip_cmd = ["wl-paste", "--no-newline"]
        elif shutil.which("xclip"):
            clip_cmd = ["xclip", "-selection", "clipboard", "-o"]
        if clip_cmd is None:
            print("speak: no clipboard tool found (wl-paste/xclip)", file=sys.stderr)
            return 1
        res = subprocess.run(clip_cmd, capture_output=True)
        text = res.stdout.decode("utf-8", errors="replace")
        is_md = False
        name = "clipboard"
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
        is_md = args.file.endswith((".md", ".markdown"))
        name = os.path.basename(args.file)
    else:
        text = sys.stdin.read()
        is_md = False
        name = "stdin"

    if is_md or re.search(r"^#{1,6}\s|```|\[.+\]\(.+\)", text, flags=re.MULTILINE):
        text = strip_markdown(text)
    text = normalize_text(text)

    chunks = chunk_text(text)
    if not chunks:
        print("speak: no readable text found", file=sys.stderr)
        return 1

    lang = args.lang if args.lang != "auto" else detect_lang(text)

    wants_cb = bool(args.voice or args.temperature is not None or args.exaggeration is not None)
    engine = args.engine if args.engine != "auto" else ("chatterbox" if wants_cb else "piper")
    if engine == "piper" and wants_cb:
        print("speak: --voice/--temperature/--exaggeration are chatterbox-only; ignored",
              file=sys.stderr)

    print(f"speak: {len(chunks)} chunks, lang={lang}, engine={engine}", file=sys.stderr)

    if args.dry_run:
        print("\n---\n".join(chunks))
        return 0

    if not args.out and not shutil.which("mpv"):
        print("speak: mpv not found — install mpv, or use --out FILE", file=sys.stderr)
        return 1

    qc = {"fixes": 0}
    if engine == "piper":
        synth, sr = make_piper_synth(lang)
    else:
        synth, sr = make_chatterbox_synth(args, lang, qc)

    silence = np.zeros((1, int(sr * SILENCE_SEC)), dtype=np.int16)

    if args.out:
        pieces = []
        for i, chunk in enumerate(chunks, 1):
            print(f"speak: generating {i}/{len(chunks)}", file=sys.stderr)
            pieces += [synth(chunk), silence]
        wav = np.concatenate(pieces, axis=1)
        if args.out.endswith(".mp3"):
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                save_wav(tmp.name, wav, sr)
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name, "-b:a", "128k", args.out],
                check=True,
            )
            os.unlink(tmp.name)
        else:
            save_wav(args.out, wav, sr)
        if qc["fixes"]:
            print(f"speak: {qc['fixes']} chunks retried for artifacts", file=sys.stderr)
        print(f"speak: saved {args.out}", file=sys.stderr)
        return 0

    player = Player(name, lang, chunks, synth, sr, silence, args.speed, qc, engine=engine)
    return player.run()


if __name__ == "__main__":
    sys.exit(main())
