"""Writing synthesized audio to disk."""

import os
import subprocess
import tempfile
import wave

import numpy as np


def save_wav(path: str, samples: np.ndarray, sr: int):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.ascontiguousarray(samples, dtype="<i2").tobytes())


def export(path: str, wav: np.ndarray, sr: int):
    """Write .wav directly; any other extension is encoded by ffmpeg."""
    if path.lower().endswith(".wav"):
        save_wav(path, wav, sr)
        return
    with tempfile.TemporaryDirectory(prefix="speak-") as tmpdir:
        tmp = os.path.join(tmpdir, "out.wav")
        save_wav(tmp, wav, sr)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp]
        if path.lower().endswith(".mp3"):
            cmd += ["-b:a", "128k"]
        subprocess.run(cmd + [path], check=True)
