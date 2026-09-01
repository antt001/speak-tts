import os
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from speak import (  # noqa: E402
    MAX_CHUNK,
    chunk_text,
    detect_lang,
    normalize_text,
    part_target_sec,
    save_wav,
    strip_markdown,
)


class TestStripMarkdown:
    def test_code_blocks_replaced(self):
        out = strip_markdown("before\n```py\nx = 1\n```\nafter")
        assert "x = 1" not in out
        assert "before" in out and "after" in out

    def test_links_keep_text(self):
        assert strip_markdown("see [the docs](https://example.com) now") == "see the docs now"

    def test_headers_and_bullets(self):
        out = strip_markdown("## Title\n- item one\n1. item two")
        assert out == "Title\nitem one\nitem two"

    def test_emphasis_unwrapped(self):
        assert strip_markdown("**bold** and _sloped_") == "bold and sloped"

    def test_bare_urls_become_link(self):
        assert "example.com" not in strip_markdown("go to https://example.com/x?y=1 today")


class TestNormalizeText:
    def test_stacked_punctuation_collapsed(self):
        assert normalize_text("wow!!! really?!?") == "wow! really?"

    def test_emoji_stripped(self):
        assert normalize_text("done 🎉🎉 next").split() == ["done", "next"]

    def test_hebrew_and_russian_kept(self):
        text = "שלום עולם, привет мир."
        assert normalize_text(text) == text


class TestChunkText:
    def test_short_text_single_chunk(self):
        assert chunk_text("One sentence. Another one.") == ["One sentence. Another one."]

    def test_chunks_respect_max_len(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(60))
        chunks = chunk_text(text)
        assert len(chunks) > 1
        assert all(len(c) <= MAX_CHUNK for c in chunks)

    def test_nothing_lost(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(60))
        assert " ".join(chunk_text(text)) == text

    def test_oversized_sentence_split(self):
        text = "word " * 200  # a single 1000-char "sentence"
        chunks = chunk_text(text)
        assert all(len(c) <= MAX_CHUNK for c in chunks)

    def test_tiny_chunks_merged(self):
        chunks = chunk_text("Hi. " * 5)
        assert len(chunks) == 1

    def test_empty_input(self):
        assert chunk_text("   \n  ") == []


class TestDetectLang:
    @pytest.mark.parametrize("text,lang", [
        ("The quick brown fox jumps over the lazy dog", "en"),
        ("שלום, זוהי בדיקה של המערכת", "he"),
        ("Привет, это проверка системы", "ru"),
        ("Update: הפגישה נדחתה למחר", "he"),  # mixed, Hebrew-dominant
        ("", "en"),  # nothing to go on: default
        ("12345 !!!", "en"),
    ])
    def test_detection(self, text, lang):
        assert detect_lang(text) == lang


class TestSaveWav:
    def test_roundtrip(self, tmp_path):
        sr = 22050
        samples = (np.sin(np.linspace(0, 440 * 2 * np.pi, sr)) * 20000).astype(np.int16).reshape(1, -1)
        path = str(tmp_path / "out.wav")
        save_wav(path, samples, sr)
        with wave.open(path) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, sr)
            back = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        assert np.array_equal(back, samples[0])


class TestPartTargetSec:
    def test_first_part_flushes_immediately(self):
        assert part_target_sec(0.0) == 0.0

    def test_grows_then_caps(self):
        assert part_target_sec(20.0) == 10.0
        assert part_target_sec(1000.0) == 45.0
