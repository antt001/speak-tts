"""Player logic against a fake mpv: the document timeline, global seek, and
keeping playback in document order when backfill parts sit out of order in
the playlist."""

import shutil

import pytest

from speak_tts.player import DEFAULT_RATE, Player, fmt_time, part_target_sec

CHUNK_CHARS = 100
N_CHUNKS = 6


class FakeMpv:
    """Records commands and applies the property changes a real mpv would."""

    def __init__(self, pos=0, time_pos=0.0):
        self.props = {"playlist-pos": pos, "time-pos": time_pos, "pause": False,
                      "idle-active": False, "duration": 1.0}
        self.calls = []

    def get(self, prop):
        return self.props.get(prop)

    def cmd(self, *args):
        self.calls.append(args)
        if args[0] == "set_property":
            self.props[args[1]] = args[2]
        elif args[0] == "seek":
            self.props["time-pos"] = args[1]
        elif args[0] == "cycle":
            self.props[args[1]] = not self.props[args[1]]


@pytest.fixture
def player():
    p = Player("test", "en", ["x" * CHUNK_CHARS] * N_CHUNKS, synth=None, sr=1,
               silence=None, speed=1.0)
    yield p
    shutil.rmtree(p.tmpdir, ignore_errors=True)


def set_parts(player, *ranges, dur=10.0):
    """Parts in playlist order, each covering chunks [c0, c1] with `dur` seconds."""
    s = player.state
    s.parts = [{"path": f"p{i}.wav", "dur": dur, "c0": c0, "c1": c1}
               for i, (c0, c1) in enumerate(ranges)]
    s.chars_done = sum((c1 - c0 + 1) * CHUNK_CHARS for c0, c1 in ranges)
    s.sec_done = dur * len(ranges)


def test_part_target_sec():
    assert part_target_sec(0.0) == 0.0  # very first part: flush after one chunk
    assert part_target_sec(20.0) == 10.0
    assert part_target_sec(1000.0) == 45.0  # capped at GROUP_SEC


@pytest.mark.parametrize("sec,out", [(0, "00:00"), (75.9, "01:15"), (3725, "1:02:05"), (-3, "00:00")])
def test_fmt_time(sec, out):
    assert fmt_time(sec) == out


class TestTimeline:
    def test_nothing_generated_is_one_estimated_hole(self, player):
        segs, total = player.timeline(player.state.snapshot())
        assert segs == [(0.0, pytest.approx(total), None, 0, N_CHUNKS - 1)]
        assert total == pytest.approx(N_CHUNKS * CHUNK_CHARS * DEFAULT_RATE)

    def test_parts_in_document_order_with_hole(self, player):
        # playlist order: chunks 0-1, then a jump to 4-5; chunks 2-3 not generated
        set_parts(player, (0, 1), (4, 5))
        segs, total = player.timeline(player.state.snapshot())
        # measured rate: 20s / 400 chars → the 200-char hole is estimated at 10s
        assert [(s[2], s[3], s[4]) for s in segs] == [(0, 0, 1), (None, 2, 3), (1, 4, 5)]
        assert [s[:2] for s in segs] == [(0, 10), (10, 20), (20, 30)]
        assert total == 30


class TestSeek:
    def test_within_current_part(self, player):
        set_parts(player, (0, 1), (2, 3))
        mpv = FakeMpv(pos=0, time_pos=7.0)
        player.seek_global(mpv, -5)
        assert mpv.calls == [("seek", 2.0, "absolute")]

    def test_into_next_part_switches_playlist(self, player):
        set_parts(player, (0, 1), (2, 3))
        mpv = FakeMpv(pos=0, time_pos=2.0)
        player.seek_global(mpv, 10)  # global 12s → part 1 at 2s
        assert mpv.props["playlist-pos"] == 1
        assert ("seek", 2.0, "absolute") in mpv.calls
        assert mpv.props["pause"] is False  # playing state restored

    def test_past_buffer_jumps_generation(self, player):
        set_parts(player, (0, 1), (2, 3))  # chunks 4-5 are a 10s hole at 20-30s
        mpv = FakeMpv(pos=1, time_pos=6.0)
        player.seek_global(mpv, 10)  # global 26s → second chunk of the hole
        s = player.state
        assert (s.jump_chunk, s.jump_pending, s.pending_pos) == (5, True, 26.0)
        assert mpv.calls == []  # playback continues until the jump part lands

    def test_seek_back_into_buffer_cancels_pending_jump(self, player):
        set_parts(player, (0, 1), (2, 3))
        s = player.state
        s.jump_chunk, s.jump_pending, s.pending_pos = 4, True, 25.0
        mpv = FakeMpv(pos=1, time_pos=1.0)
        player.seek_global(mpv, -10)  # compounds from the pending 25s, not from 11s
        assert (s.jump_chunk, s.jump_pending, s.pending_pos) == (None, False, None)
        assert mpv.calls == [("seek", 5.0, "absolute")]


class TestPlaylistOrder:
    def advance(self, player, mpv, to):
        assert player.tick_playlist(mpv)  # first tick records the current part
        mpv.props["playlist-pos"] = to  # mpv auto-advances to the next playlist entry
        return player.tick_playlist(mpv)

    def test_skips_to_backfilled_successor(self, player):
        # playlist: 0-1, jump part 4-5, backfill 2-3 — after 0-1 comes 2-3, not 4-5
        set_parts(player, (0, 1), (4, 5), (2, 3))
        mpv = FakeMpv(pos=0)
        assert self.advance(player, mpv, to=1)
        assert mpv.props["playlist-pos"] == 2

    def test_missing_successor_pauses_and_requests_it(self, player):
        set_parts(player, (0, 1), (4, 5))
        mpv = FakeMpv(pos=0)
        assert self.advance(player, mpv, to=1)
        s = player.state
        assert mpv.props["pause"] is True
        assert (s.jump_chunk, s.jump_pending, s.jump_wait) == (2, True, True)

    def test_end_of_document_stops(self, player):
        # the last chunk played; the backfill part after it in the playlist is earlier text
        set_parts(player, (4, 5), (0, 3))
        mpv = FakeMpv(pos=0)
        assert self.advance(player, mpv, to=1) is False


class TestKeys:
    def test_escape_sequences_split(self, player, monkeypatch):
        seeks = []
        monkeypatch.setattr(player, "seek_global", lambda ipc, d: seeks.append(d))
        assert player.handle_keys(FakeMpv(), b"\x1b[C\x1b[C\x1b[D") is True
        assert seeks == [10.0, 10.0, -10.0]

    def test_quit_stops_processing(self, player):
        mpv = FakeMpv()
        assert player.handle_keys(mpv, b" q ") is False
        assert mpv.props["pause"] is True  # first space handled, the one after q not

    def test_speed_clamped(self, player):
        mpv = FakeMpv()
        player.handle_keys(mpv, b"]" * 20)
        assert player.speed == 4.0
        player.handle_keys(mpv, b"[" * 20)
        assert player.speed == 0.25
