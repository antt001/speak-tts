import pytest

from speak_tts.text import (
    MAX_CHUNK,
    chunk_text,
    detect_lang,
    normalize_text,
    prepare,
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

    def test_snake_case_kept(self):
        assert strip_markdown("call get_user_name now") == "call get_user_name now"

    def test_underscore_emphasis_unwrapped(self):
        assert strip_markdown("an __important__ word") == "an important word"

    def test_nested_list_items_kept(self):
        out = strip_markdown("- top item\n    - nested item\n- next")
        assert out.split("\n") == ["top item", "nested item", "next"]

    def test_list_continuation_paragraph_kept(self):
        out = strip_markdown("1. step one\n\n    more about step one\n")
        assert "more about step one" in out

    def test_indented_code_block_dropped(self):
        out = strip_markdown("Intro paragraph.\n\n    x = compute()\n    y = x + 1\n\nAfter.")
        assert "compute" not in out and "y = x" not in out
        assert "Intro paragraph." in out and "After." in out

    def test_comparison_signs_not_treated_as_html(self):
        assert strip_markdown("if a < b and c > d then") == "if a < b and c > d then"

    def test_html_tags_and_comments_removed(self):
        out = strip_markdown("one <br/> two <!-- hidden --> three <b>four</b>")
        assert out.split() == ["one", "two", "three", "four"]


class TestNormalizeText:
    def test_stacked_punctuation_collapsed(self):
        assert normalize_text("wow!!! really?!?") == "wow! really?"

    def test_emoji_stripped(self):
        assert normalize_text("done 🎉🎉 next").split() == ["done", "next"]

    def test_curly_apostrophes_kept(self):
        assert normalize_text("don’t ‘quote’ it’s") == "don't 'quote' it's"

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

    def test_oversized_sentence_after_short_one(self):
        text = "Short sentence here, with enough words to pass thirty. " + "word " * 200
        chunks = chunk_text(text)
        assert all(len(c) <= MAX_CHUNK for c in chunks)
        assert chunks[0].startswith("Short sentence")

    def test_hard_cut_respects_max_len(self):
        chunks = chunk_text("x" * 600)
        assert all(len(c) <= MAX_CHUNK for c in chunks)
        assert "".join(chunks) == "x" * 600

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


class TestPrepare:
    def test_markdown_detected_without_md_extension(self):
        assert prepare("# Title\n\nSee [docs](https://x.y) now.") == ["Title See docs now."]

    def test_plain_text_untouched_by_markdown_rules(self):
        assert prepare("keep_this name") == ["keep_this name"]

    def test_empty(self):
        assert prepare("  🎉  ") == []
