import copy
import json

import pytest

from tetrisbot import replay_parser as rp
from tetrisbot.synthetic import Style, make_replay
from tetrisbot.tetris_engine import all_candidates


@pytest.fixture(scope="module")
def raw():
    return make_replay([Style(), Style(well_column=9, well_bonus=1)], seed=5, rounds=2, max_frames=2400)


@pytest.fixture(scope="module")
def parsed(raw):
    return rp.parse(json.loads(json.dumps(raw)))


def test_rebuild_matches_recorded_stats(parsed):
    assert len(parsed.players) == 4 and all(p.valid for p in parsed.players), rp.describe(parsed)


def test_boards_follow_from_each_other(parsed):
    """before + piece - full rows + garbage == after, and after == next before."""
    checked = 0
    for player in parsed.players:
        for i, p in enumerate(player.placements):
            b = p.before.copy()
            assert all(not b.occupied(x, y) for x, y in p.cells)                          # no overlap
            assert any(y == 0 or b.masks[y - 1] >> x & 1 for x, y in p.cells)             # resting on something
            b.place(p.cells, 1)
            assert b.clear_lines() == (p.lines, p.garbage_cleared)
            assert p.after.masks[p.garbage_added:] == b.masks[:40 - p.garbage_added]
            assert not (p.lines and p.garbage_added)
            if i + 1 < len(player.placements):
                following = player.placements[i + 1]
                assert following.before.cells == p.after.cells
                assert following.spawn_frame >= p.spawn_frame
            checked += 1
    assert checked > 400


def test_player_choice_is_always_among_the_candidates(parsed):
    for player in parsed.players:
        for p in player.placements:
            options = all_candidates(p.before, p.current, p.held, p.preview, p.can_hold)
            assert [c for c in options if (c.cells, c.spin, c.hold) == (p.cells, p.spin, p.used_hold)], p.index


def test_a_changed_input_is_caught(raw):
    bad = copy.deepcopy(raw)
    events = bad["replay"]["rounds"][0][0]["replay"]["events"]
    presses = [i for i, e in enumerate(events) if e["type"] == "keydown" and e["data"]["key"] == "moveLeft"]
    for i in presses[5:25]:
        events[i]["data"]["key"] = "moveRight"
    assert not rp.parse(bad).players[0].valid


def test_missing_stats_are_not_trusted(raw):
    bad = copy.deepcopy(raw)
    del bad["replay"]["rounds"][0][0]["replay"]["results"]
    player = rp.parse(bad).players[0]
    assert not player.valid and "cannot be verified" in player.error


def test_wrong_layouts_give_clear_errors(tmp_path):
    for content, message in (("not json", "not JSON"), ('{"data": []}', "older"), ('{"replay": {}}', "rounds")):
        f = tmp_path / "x.ttrm"
        f.write_text(content)
        with pytest.raises(rp.ReplayFormatError, match=message):
            rp.load(f)


def test_old_garbage_rules_are_refused(raw):
    old = {**raw, "ts": "2024-09-01T00:00:00.000Z"}
    assert all("before the garbage rules" in p.error for p in rp.parse(old).players)


def test_a_piece_locked_on_the_last_frame_counts(raw):
    """A losing player's last hard drop is recorded on the end frame itself."""
    short = copy.deepcopy(raw)
    player = short["replay"]["rounds"][0][0]["replay"]
    drop = [e["frame"] for e in player["events"] if e["type"] == "keydown" and e["data"]["key"] == "hardDrop"][9]
    player["frames"] = drop
    player["events"] = [e for e in player["events"] if e["frame"] <= drop]
    assert len(rp.parse(short).players[0].placements) == 10


def test_spins_by_any_piece_are_counted():
    from tetrisbot.tetris_engine import Engine
    engine = Engine({"seed": 1})
    engine._count("s", "mini", 2, False)
    engine._count("t", "normal", 2, False)
    assert engine.clears == {"minitspindoubles": 1, "tspindoubles": 1} and engine.stats["tspins"] == 2
