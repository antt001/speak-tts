import wave

import numpy as np

from speak_tts.audio import export, save_wav


def tone(sr: int) -> np.ndarray:
    return (np.sin(np.linspace(0, 440 * 2 * np.pi, sr)) * 20000).astype(np.int16).reshape(1, -1)


def read_wav(path):
    with wave.open(str(path)) as w:
        params = (w.getnchannels(), w.getsampwidth(), w.getframerate())
        return params, np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def test_save_wav_roundtrip(tmp_path):
    sr = 22050
    samples = tone(sr)
    save_wav(str(tmp_path / "out.wav"), samples, sr)
    params, back = read_wav(tmp_path / "out.wav")
    assert params == (1, 2, sr)
    assert np.array_equal(back, samples[0])


def test_export_wav_needs_no_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")  # ffmpeg unreachable: .wav must not need it
    samples = tone(16000)
    export(str(tmp_path / "OUT.WAV"), samples, 16000)
    _, back = read_wav(tmp_path / "OUT.WAV")
    assert np.array_equal(back, samples[0])
