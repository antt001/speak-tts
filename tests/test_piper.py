import os

import pytest

from speak_tts.engines import piper


def test_noa_download_failure_is_reported(monkeypatch, capsys, tmp_path):
    def fail(url, dest, label):
        raise OSError("offline")
    monkeypatch.setattr(piper, "download", fail)
    with pytest.raises(SystemExit):
        piper._fetch("https://example.invalid/x", str(tmp_path / "x"), "Noa Hebrew voice")
    assert "Noa Hebrew voice download failed: offline" in capsys.readouterr().err


@pytest.mark.skipif(
    not all(map(os.path.exists, [os.path.join(piper.PIPER_VOICE_DIR, f"{piper.NOA}.onnx"), piper.RENIKUD_PATH])),
    reason="Noa is not downloaded")
def test_noa_speaks_english_and_numbers_inside_hebrew(monkeypatch):
    monkeypatch.delenv("SPEAK_PIPER_VOICE_HE", raising=False)
    synth, sr = piper.make_synth("he")
    without, full = synth("הוספתי של שניות."), synth("הוספתי timeout של 60 שניות.")
    assert full.ndim == 2 and full.shape[0] == 1 and full.dtype == "int16"
    assert full.shape[1] > without.shape[1] + sr * 0.4
    assert synth("...").shape == (1, 1)
