import pytest

from speak_tts.engines import choose_engine, load_engine


@pytest.mark.parametrize("requested,lang,cb_opts,engine", [
    ("auto", "en", False, "kokoro"),
    ("auto", "he", False, "piper"),
    ("auto", "ru", False, "piper"),
    ("auto", "en", True, "chatterbox"),
    ("auto", "he", True, "chatterbox"),
    ("piper", "en", False, "piper"),
    ("chatterbox", "ru", False, "chatterbox"),
    ("kokoro", "en", False, "kokoro"),
])
def test_choose_engine(requested, lang, cb_opts, engine):
    assert choose_engine(requested, lang, cb_opts) == (engine, [])


def test_kokoro_falls_back_to_piper_for_other_languages():
    engine, notices = choose_engine("kokoro", "he", False)
    assert engine == "piper"
    assert notices == ["kokoro has no he voice; using piper"]


def test_chatterbox_options_ignored_on_other_engines():
    engine, notices = choose_engine("kokoro", "en", True)
    assert engine == "kokoro"
    assert len(notices) == 1 and "chatterbox-only" in notices[0]


def test_load_engine_rejects_unknown():
    with pytest.raises(ValueError):
        load_engine("espeak", "en", {"fixes": 0})
