import argparse
import io
import sys

import pytest

from speak_tts import __version__
from speak_tts.cli import InputError, build_parser, main, playback_speed, read_input


class TestPlaybackSpeed:
    @pytest.mark.parametrize("value", ["0.25", "1", "4"])
    def test_accepts_range(self, value):
        assert playback_speed(value) == float(value)

    @pytest.mark.parametrize("value", ["0", "-1", "4.5"])
    def test_rejects_outside_range(self, value):
        with pytest.raises(argparse.ArgumentTypeError):
            playback_speed(value)


class TestReadInput:
    def test_markdown_file(self, tmp_path):
        f = tmp_path / "notes.md"
        f.write_text("# Hi", encoding="utf-8")
        args = build_parser().parse_args([str(f)])
        assert read_input(args) == ("# Hi", True, "notes.md")

    def test_missing_file_is_input_error(self, tmp_path):
        args = build_parser().parse_args([str(tmp_path / "nope.txt")])
        with pytest.raises(InputError, match="No such file"):
            read_input(args)

    def test_non_utf8_file_is_input_error(self, tmp_path):
        f = tmp_path / "latin1.txt"
        f.write_bytes(b"caf\xe9")
        args = build_parser().parse_args([str(f)])
        with pytest.raises(InputError):
            read_input(args)


def run_main(monkeypatch, argv, stdin=""):
    monkeypatch.setattr(sys, "argv", ["speak", *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    return main()


def test_version(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_main(monkeypatch, ["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_dry_run_from_stdin(monkeypatch, capsys):
    # --dry-run exits before any engine loads, so this needs no models
    assert run_main(monkeypatch, ["--dry-run"], stdin="Привет, мир. Это проверка.") == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "Привет, мир. Это проверка."
    assert "lang=ru, engine=piper" in captured.err


def test_missing_file_exits_1(monkeypatch, capsys, tmp_path):
    assert run_main(monkeypatch, [str(tmp_path / "nope.md")]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_nothing_readable_exits_1(monkeypatch, capsys):
    assert run_main(monkeypatch, ["--dry-run"], stdin="🎉🎉") == 1
    assert "no readable text" in capsys.readouterr().err
