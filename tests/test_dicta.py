from importlib import metadata

import pytest

from speak_tts.engines import dicta


@pytest.fixture
def no_downloads(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("must not download")
    monkeypatch.setattr(dicta, "download", fail)


def fake_version(installed):
    def version(name):
        if installed is None:
            raise metadata.PackageNotFoundError(name)
        return installed
    return version


def test_not_installed_skips_without_downloading(monkeypatch, capsys, no_downloads):
    monkeypatch.setattr(dicta.metadata, "version", fake_version(None))
    assert dicta.load_dicta() is None
    err = capsys.readouterr().err
    assert "not installed" in err and "speak-tts[hebrew]" in err


@pytest.mark.parametrize("installed", ["1.0.0", "1.0.2", "1.0.8"])
def test_broken_versions_skipped(monkeypatch, capsys, no_downloads, installed):
    monkeypatch.setattr(dicta.metadata, "version", fake_version(installed))
    assert dicta.load_dicta() is None
    assert f"dicta-onnx {installed} is broken" in capsys.readouterr().err


def test_missing_custom_model_never_downloaded(monkeypatch, capsys, no_downloads, tmp_path):
    monkeypatch.setattr(dicta.metadata, "version", fake_version("1.0.9"))
    monkeypatch.setenv("DICTA_MODEL", str(tmp_path / "nope.onnx"))
    assert dicta.load_dicta() is None
    assert "dicta model not found" in capsys.readouterr().err


@pytest.mark.parametrize("version,expected", [
    ("1.0.9", (1, 0, 9)), ("1.0.10", (1, 0, 10)), ("2.0", (2, 0)), ("1.1.0rc1", (1, 1, 0)),
])
def test_version_tuple(version, expected):
    assert dicta._version_tuple(version) == expected
    assert (dicta._version_tuple(version) >= dicta.MIN_VERSION) == (expected >= (1, 0, 9))
