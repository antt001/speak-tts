"""Streaming player: a generator thread synthesizes parts while mpv plays them,
under a small TUI with global seek across parts.

Seeking past the buffered edge jumps generation to the seek target instead of
waiting for everything in between; skipped chunks are backfilled afterwards.
"""

import os
import select
import shutil
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
import types

import numpy as np

from .audio import save_wav
from .mpv import MpvIPC

GROUP_SEC = 45        # steady-state part length
SILENCE_SEC = 0.25
SEEK_STEP = 10.0
SPEED_STEP = 0.25
DEFAULT_RATE = 0.065  # sec of speech per char, until measured
TUI_LINES = 4


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    if sec >= 3600:
        return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
    return f"{sec // 60:02d}:{sec % 60:02d}"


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
        out += "\n".join(f"{line[:cols]}\x1b[K" for line in lines)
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
        failure = None  # printed after the TUI is torn down
        mpv_exit = None  # set if mpv exited on its own (we only ever stop it in cleanup)
        gen_thread = None
        tty_fd, tty_saved = None, None
        try:
            try:
                ipc = MpvIPC(sock_path, proc)
            except RuntimeError:
                failure = "mpv did not start (check that `mpv --no-video somefile.wav` works)"
                return 1  # the finally block still cleans up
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
                # a dead generator can't deliver more audio: stop once playback
                # has nothing left to play instead of buffering forever
                if s.error and (not s.parts or s.jump_wait or bool(ipc.get("idle-active"))):
                    failure = f"generation failed: {s.error}"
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
        except OSError as e:  # includes broken pipe / reset / IPC timeout
            if proc.poll() is None:  # mpv still alive: a real IPC failure
                failure = f"lost contact with mpv: {e}"
                rc = 1
            # otherwise mpv exited; reported below from its exit code
        finally:
            mpv_exit = proc.poll()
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
            if failure is None and mpv_exit:  # non-zero: mpv crashed or rejected its options
                failure = f"mpv exited unexpectedly (exit code {mpv_exit})"
                rc = 1
            if failure:
                print(f"speak: {failure}", file=sys.stderr)
        return rc
