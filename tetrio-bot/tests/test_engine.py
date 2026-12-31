import random

import pytest

from tetrisbot.pathfinder import find_path
from tetrisbot.tetris_engine import (CELLS, GARBAGE, KICKS, PIECES, Board, Engine, GarbageQueue, LEAGUE, Queue7Bag,
                                     UnsupportedOptions, all_candidates, detect_spin, is_long_kick, legal_placements)


def board(*rows):
    """Builds a board from text rows, top first. '.' empty, 'G' garbage."""
    return Board([[0 if c == "." else GARBAGE if c == "G" else 1 for c in r] for r in reversed(rows)])


def test_piece_shapes():
    for p in PIECES:
        assert all(len(set(r)) == 4 for r in CELLS[p])
    assert sorted(CELLS["t"][0]) == [(0, 1), (1, 0), (1, 1), (2, 1)]


def test_bag_has_each_piece_once():
    q = Queue7Bag(12345)
    for _ in range(20):
        assert sorted(q.pop() for _ in range(7)) == sorted(PIECES)


def test_collision_with_walls_floor_and_blocks():
    b = board("..........", "XXXX......")
    assert b.legal("o", 0, 4, 1) and not b.legal("o", 0, 3, 1)
    assert not b.legal("o", 0, 4, 0)          # through the floor
    assert not b.legal("o", 0, 9, 5) and not b.legal("o", 0, -1, 5)


def test_line_clear_shifts_rows_and_counts_garbage():
    b = board("X.........", "GGGGGGGGGG", ".XXXXXXXXX", "XXXXXXXXXX")
    assert b.clear_lines() == (2, 1)
    assert [bin(m).count("1") for m in b.masks[:3]] == [9, 1, 0]
    assert len(b.cells) == len(b.masks) == 40


def test_garbage_enters_from_below():
    b = board("X.........")
    b.insert_garbage(3, 1)
    assert b.cells[0] == [8, 8, 8, 0, 8, 8, 8, 8, 8, 8] and b.cells[1][0] == 1


def test_t_spin_double():
    b = board("...XX.....", "X...XXXXXX", "XX.XXXXXXX")
    hits = [c for c in legal_placements(b, "t") if c.lines == 2]
    assert [(c.spin, c.r) for c in hits] == [("normal", 2)]


def test_unsupported_rules_are_refused():
    with pytest.raises(UnsupportedOptions, match="bagtype"):
        Engine({"bagtype": "classic"})


def test_opener_phase_cancels_double():
    q = GarbageQueue({**LEAGUE})
    from tetrisbot.tetris_engine import Incoming
    q.receive(Incoming(0, 5, 1, 1, 2))
    assert q.cancel(2, pieces=3) == 0 and q.size == 1
    q.receive(Incoming(0, 4, 1, 2, 2))
    assert q.cancel(2, pieces=30) == 0 and q.size == 3


def slow_search(b, piece, rules="all-mini+"):
    """Plain one-state-at-a-time search, to check the fast bitwise one."""
    kicks = KICKS["SRS+"].get(piece + "_kicks", KICKS["SRS+"]["kicks"])
    start = (4 if piece == "o" else 3, 22, 0, "none")
    seen, todo, out = {start}, [start], set()
    while todo:
        x, y, r, spin = todo.pop()
        new = [(x + d, y, r, "none") for d in (-1, 1) if b.legal(piece, r, x + d, y)]
        if b.legal(piece, r, x, y - 1):
            new.append((x, y - 1, r, "none"))
        else:
            out.add((tuple(sorted((x + cx, y - cy) for cx, cy in CELLS[piece][r])), spin))
        for turn in (1, 2, 3):
            to = (r + turn) % 4
            for dx, dy in ((0, 0), *kicks[f"{r}{to}"]):
                if b.legal(piece, to, x + dx, y - dy):
                    new.append((x + dx, y - dy, to, detect_spin(b, piece, x + dx, y - dy, to,
                                                                 is_long_kick(r, to, dx, dy), rules)))
                    break
        for s in new:
            if s not in seen:
                seen.add(s)
                todo.append(s)
    return out


def messy_board(rnd):
    rows = []
    for y in range(rnd.randint(0, 16)):
        rows.append([0 if rnd.random() < rnd.choice([.15, .35, .6]) else 1 for _ in range(10)])
        if all(rows[-1]):
            rows[-1][rnd.randrange(10)] = 0
    return Board(rows)


def test_placements_match_exhaustive_search():
    rnd = random.Random(4)
    spins = 0
    for _ in range(120):
        b, p = messy_board(rnd), rnd.choice(PIECES)
        fast = {(c.cells, c.spin) for c in legal_placements(b, p)}
        want = slow_search(b, p)
        assert fast == want
        spins += sum(s != "none" for _, s in fast)
    assert spins > 20


def test_paths_reach_their_placement():
    rnd = random.Random(8)
    tried = 0
    for _ in range(25):
        b, p = messy_board(rnd), rnd.choice(PIECES)
        for c in legal_placements(b, p):
            path = find_path(b, p, c.cells, c.spin, (4 if p == "o" else 3, 22, 0))
            if c.spin != "none" or path is not None:
                assert path and path[-1] == "hardDrop"
                tried += 1
    assert tried > 300


def test_hold_candidates_use_next_piece_when_hold_is_empty():
    b = Board()
    out = all_candidates(b, "t", None, ["i", "o"])
    assert {c.piece for c in out if c.hold} == {"i"} and {c.piece for c in out if not c.hold} == {"t"}
    assert not [c for c in all_candidates(b, "t", None, ["i"], can_hold=False) if c.hold]
