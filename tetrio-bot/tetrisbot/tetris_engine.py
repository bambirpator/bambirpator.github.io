"""Frame-accurate TETR.IO game engine, plus a legal-placement generator.

The simulation is a Python port of the engine in `@haelp/teto` 4.2.9 (MIT, see
ENGINE_LICENSE.txt), an open-source TETR.IO client. Piece, kick and corner tables
in engine_data.json were exported from the same package. `tools/oracle.mjs` runs the
original so that tests can compare the two, frame by frame.

Coordinates: board row 0 is the floor and y points up. A piece's (x, y) is the
top-left of its rotation box, so a cell (cx, cy) sits at column x+cx, row y-cy.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple

DATA = json.loads((Path(__file__).parent / "engine_data.json").read_text())
PIECES = "zlosijt"
PIECE_ID = {p: i + 1 for i, p in enumerate(PIECES)}  # 0 is an empty cell
GARBAGE = 8
CELLS = {p: [[tuple(c) for c in r] for r in DATA["pieces"][p]["cells"]] for p in PIECES}
WIDTHS = {p: DATA["pieces"][p]["w"] for p in PIECES}
KICKS = DATA["kicks"]
T_CORNERS = DATA["corners"]["t"]
SPIN_RANK = {None: 0, "none": 0, "mini": 1, "normal": 2}

COLS = 10
VISIBLE = 20
ROWS = 40


# ---------------------------------------------------------------- random numbers
class RNG:
    """The Lehmer generator TETR.IO uses for bags and garbage holes."""

    def __init__(self, seed: int):
        self.value = seed % 2147483647
        if self.value <= 0:
            self.value += 2147483646

    def next(self) -> int:
        self.value = 16807 * self.value % 2147483647
        return self.value

    def random(self) -> float:
        return (self.next() - 1) / 2147483646

    def shuffle(self, items: list) -> list:
        for i in range(len(items) - 1, 0, -1):
            r = int(self.random() * (i + 1))
            items[i], items[r] = items[r], items[i]
        return items


class Queue7Bag:
    def __init__(self, seed: int):
        self.rng = RNG(seed)
        self.items: list[str] = []
        self.fill()

    def fill(self, length: int = 14) -> None:
        while len(self.items) < length:
            self.items += self.rng.shuffle(list(PIECES))

    def pop(self) -> str:
        self.fill()
        return self.items.pop(0)

    def peek(self, n: int) -> list[str]:
        self.fill(max(14, n))
        return self.items[:n]


# ---------------------------------------------------------------- board
class Board:
    """`cells[y][x]` holds 0, a piece id or GARBAGE; `masks[y]` is its occupancy."""

    def __init__(self, cells: list[list[int]] | None = None):
        self.cells = [list(r) for r in cells] if cells else []
        while len(self.cells) < ROWS:
            self.cells.append([0] * COLS)
        self.remask()

    def remask(self) -> None:
        self.masks = [sum(1 << x for x, c in enumerate(r) if c) for r in self.cells]

    def occupied(self, x: int, y: int) -> bool:
        return not (0 <= x < COLS and 0 <= y < ROWS) or bool(self.masks[y] >> x & 1)

    def legal(self, piece: str, rotation: int, x: int, y: int) -> bool:
        masks = self.masks
        for cx, cy in CELLS[piece][rotation]:
            col, row = x + cx, y - cy
            if col < 0 or col >= COLS or row < 0 or row >= ROWS or masks[row] >> col & 1:
                return False
        return True

    def place(self, cells, piece_id: int) -> None:
        for x, y in cells:
            if 0 <= x < COLS and 0 <= y < ROWS:
                self.cells[y][x] = piece_id
                self.masks[y] |= 1 << x

    def clear_lines(self) -> tuple[int, int]:
        full = (1 << COLS) - 1
        rows = [y for y, m in enumerate(self.masks) if m == full]
        garbage = sum(GARBAGE in self.cells[y] for y in rows)
        for y in reversed(rows):
            del self.cells[y], self.masks[y]
            self.cells.append([0] * COLS)
            self.masks.append(0)
        return len(rows), garbage

    def insert_garbage(self, column: int, size: int) -> None:
        row = [0 if column <= x < column + size else GARBAGE for x in range(COLS)]
        self.cells.insert(0, row)
        self.masks.insert(0, sum(1 << x for x, c in enumerate(row) if c))
        self.cells.pop()
        self.masks.pop()

    @property
    def empty(self) -> bool:
        return not any(self.masks)

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.cells = [list(r) for r in self.cells]
        b.masks = list(self.masks)
        return b


# ---------------------------------------------------------------- attack
ATTACK = {
    "none": [0, 0, 1, 2, 4], "mini": [0, 0, 1, 2, 10], "normal": [0, 2, 4, 6, 10],
}


def clear_attack(lines: int, spin: str, b2b: int, combo: int, combo_table: str = "multiplier",
                 chaining: bool = False) -> float:
    garbage: float = ATTACK[spin][lines]
    if lines and b2b > 0:
        if chaining:
            log = math.log1p(b2b * 0.8)
            garbage += math.floor(1 + log) + (0 if b2b == 1 else (1 + log % 1) / 3)
        else:
            garbage += 1
    if combo > 0:
        if combo_table == "multiplier":
            garbage *= 1 + 0.25 * combo
            if combo > 1:
                garbage = max(math.log1p(1.25 * combo), garbage)
        else:
            table = {"none": [0], "classic guideline": [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5],
                     "modern guideline": [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4]}[combo_table]
            garbage += table[max(0, min(combo - 1, len(table) - 1))]
    return garbage


# ---------------------------------------------------------------- garbage queue
@dataclass
class Incoming:
    frame: float
    amount: int
    size: int
    cid: int
    gameid: int


class GarbageQueue:
    def __init__(self, o: dict):
        self.o = o
        self.rng = RNG(o["seed"])
        self.queue: list[Incoming] = []
        self.last_column: int | None = None
        self.changed = False
        self.sent = 0

    @property
    def size(self) -> int:
        return sum(g.amount for g in self.queue)

    def receive(self, item: Incoming) -> None:
        if item.amount > 0:
            self.queue.append(item)
        cap = self.o["garbageabsolutecap"] or math.inf
        excess = self.size - cap
        while excess > 0:
            last = self.queue[-1]
            cut = min(last.amount, excess)
            last.amount -= cut
            excess -= cut
            if not last.amount:
                self.queue.pop()

    def confirm(self, cid: int, gameid: int, frame: int) -> None:
        for g in self.queue:
            if g.cid == cid and g.gameid == gameid:
                g.frame = frame
                return

    def reroll(self) -> int:
        buffer = math.floor(COLS / 5 + .5) if self.o["messiness_center"] else 0
        width = max(0, COLS - (self.o["garbageholesize"] - 1)) - 2 * buffer
        if self.o["messiness_nosame"] and self.last_column is not None:
            col = buffer + int(self.rng.random() * (width - 1))
            if col >= self.last_column:
                col += 1
        else:
            col = buffer + int(self.rng.random() * width)
        self.last_column = col
        return col

    def _finish_attack(self) -> None:
        self.queue.pop(0)
        if self.rng.random() < self.o["messiness_change"]:
            self.reroll()
            self.changed = True

    def cancel(self, amount: int, pieces: int) -> int:
        """Uses `amount` lines against the queue and returns what is left to send."""
        send, extra = amount, 0
        if pieces + 1 <= self.o["openerphase"] and self.size >= self.sent:
            extra = amount
        while (send > 0 or extra > 0) and self.queue:
            self.queue[0].amount -= 1
            if self.queue[0].amount <= 0:
                self._finish_attack()
            if send > 0:
                send -= 1
            else:
                extra -= 1
        self.sent += send
        return send

    def landed(self, frame: int) -> int:
        """Lines that could enter the board if a hard drop happened at `frame`."""
        return sum(g.amount for g in self.queue if g.frame + self.o["garbagespeed"] <= frame)

    def tank(self, frame: int, cap: float, hard: bool) -> list[tuple[int, int]]:
        """Returns (column, hole size) for each row that enters, first row first."""
        if not self.queue:
            return []
        self.queue.sort(key=lambda g: g.frame)
        # The source keeps its last-tank time at 0, so a timeout always rerolls.
        if self.o["messiness_timeout"] and frame >= self.o["messiness_timeout"]:
            self.reroll()
            self.changed = True
        rows = []
        for _ in range(math.floor(min(cap, self.o["garbagecapmax"]))):
            if not self.queue:
                break
            item = self.queue[0]
            if item.frame + self.o["garbagespeed"] > (frame if hard else frame - 1):
                break
            item.amount -= 1
            col = self.last_column
            if (col is None or self.rng.random() < self.o["messiness_inner"]) and not self.changed:
                col = self.reroll()
            rows.append((col or 0, item.size))
            self.changed = False
            if item.amount <= 0:
                self._finish_attack()
        return rows

    def round(self, amount: float) -> int:
        whole = math.floor(amount)
        if self.o["roundmode"] == "down" or whole == amount:
            return whole
        return whole + (self.rng.random() < amount - whole)


class NetworkCancel:
    """Cancels attacks that crossed in transit between players."""

    def __init__(self):
        self.iid = 0
        self.outgoing: dict[int, list[list[int]]] = {}

    def send(self, player: int, amount: int) -> None:
        if amount:
            self.iid += 1
            self.outgoing.setdefault(player, []).append([self.iid, amount])

    def receive(self, player: int, ackiid: int, amount: int) -> int:
        kept = []
        for item in self.outgoing.get(player, []):
            if item[0] <= ackiid:
                continue
            cut = min(item[1], amount)
            item[1] -= cut
            amount -= cut
            if item[1] > 0:
                kept.append(item)
        self.outgoing[player] = kept
        return amount


class Ramp:
    """A value that starts rising after `margin` frames."""

    def __init__(self, value: float, increase: float, margin: float):
        self.value, self.increase, self.margin, self.frame = value, increase, margin, 0

    def tick(self) -> None:
        self.frame += 1
        if self.frame > self.margin:
            self.value += self.increase / 60


# ---------------------------------------------------------------- options
LEAGUE = {
    "seed": 1, "g": .02, "gincrease": .0035, "gmargin": 7200, "gravitymay20g": True,
    "garbagemultiplier": 1, "garbageincrease": .008, "garbagemargin": 10800, "garbagespeed": 20,
    "garbagecap": 8, "garbagecapincrease": 0, "garbagecapmargin": 0, "garbagecapmax": 40,
    "garbageabsolutecap": 0, "garbageholesize": 1, "garbagespecialbonus": True, "openerphase": 14,
    "messiness_change": 1, "messiness_inner": 0, "messiness_nosame": False, "messiness_timeout": 0,
    "messiness_center": False, "roundmode": "down", "passthrough": "zero",
    "locktime": 30, "lockresets": 15, "infinite_movement": False, "infinite_hold": False,
    "allow180": True, "allow_harddrop": True, "display_hold": True, "clutch": True,
    "spinbonuses": "all-mini+", "combotable": "multiplier", "kickset": "SRS+", "bagtype": "7-bag",
    "b2bchaining": False, "b2bcharging": True, "b2bcharge_at": 4, "b2bcharge_base": 3,
    "allclears": True, "allclear_garbage": 5, "allclear_b2b": 1,
    "boardwidth": 10, "boardheight": 20, "usebombs": False, "can_undo": False, "can_retry": False,
    "handling": {"arr": 0, "das": 7, "dcd": 0, "sdf": 41, "safelock": True, "cancel": False,
                 "may20g": True, "irs": "off", "ihs": "off"},
}
"""TETRA LEAGUE options, used to fill gaps and to run simulated games. Values come from the
engine package's preset; hole and messiness values are not in it and are our own choice."""


class UnsupportedOptions(ValueError):
    pass


def check_options(o: dict) -> None:
    """Fails loudly on rules this engine does not implement."""
    problems = [
        f"{key}={o[key]!r}" for key, ok in {
            "bagtype": o["bagtype"] == "7-bag",
            "kickset": o["kickset"] in KICKS,
            "boardwidth": o["boardwidth"] == COLS,
            "boardheight": o["boardheight"] == VISIBLE,
            "usebombs": not o["usebombs"],
            "can_undo": not o["can_undo"],
            "can_retry": not o["can_retry"],
            "roundmode": o["roundmode"] in ("down", "rng"),
            "spinbonuses": o["spinbonuses"] not in ("stupid", "handheld"),
        }.items() if not ok
    ]
    if problems:
        raise UnsupportedOptions("rules not supported by this engine: " + ", ".join(problems))


# ---------------------------------------------------------------- spins
def detect_spin(board: Board, piece: str, x: int, y: int, r: int, long_kick: bool, rules: str) -> str:
    """Spin type of a piece whose last move was a rotation."""
    if rules == "none":
        return "none"
    corner = None
    if piece == "t" and rules != "mini-only":
        corner = _t_corners(board, x, y, r, long_kick)
    stuck = not (board.legal(piece, r, x - 1, y) or board.legal(piece, r, x + 1, y)
                 or board.legal(piece, r, x, y + 1) or board.legal(piece, r, x, y - 1))
    if rules == "T-spins":
        return corner or "none"
    if rules == "all":
        return corner or ("normal" if stuck else "none")
    if rules == "all-mini":
        return corner or ("mini" if stuck else "none")
    if rules == "T-spins+":
        other = "mini" if stuck and piece == "t" else "none"
    elif rules == "all+":
        other = ("mini" if piece == "t" else "normal") if stuck else "none"
    else:  # all-mini+ and mini-only
        other = "mini" if stuck else "none"
    first = corner or "none"
    return other if SPIN_RANK[other] >= SPIN_RANK[first] else first


def _t_corners(board: Board, x: int, y: int, r: int, long_kick: bool) -> str:
    if board.legal("t", r, x, y - 1):
        return "none"
    corners = front = 0
    for dx, dy, a, b in T_CORNERS[r]:
        if board.occupied(x + dx + 1, y - dy - 1):
            corners += 1
            front += r in (a, b)
    if corners < 3:
        return "none"
    return "normal" if front == 2 or long_kick else "mini"


def is_long_kick(frm: int, to: int, dx: int, dy: int) -> bool:
    """The two-row kick that makes a T-spin count as full."""
    return dy == 2 and ((dx == 1 and (frm, to) in ((2, 3), (0, 3)))
                        or (dx == -1 and (frm, to) in ((2, 1), (0, 1))))


# ---------------------------------------------------------------- engine
@dataclass
class Falling:
    piece: str
    x: int
    y: float = VISIBLE + 2.04
    r: int = 0
    highest: int = VISIBLE + 2
    locking: float = 0
    lock_resets: int = 0
    rot_resets: int = 0
    total_rotations: int = 0
    safelock: int = 0
    irs: int = 0

    @property
    def row(self) -> int:
        return math.floor(self.y)

    def cells(self) -> list[tuple[int, int]]:
        y = self.row
        return [(self.x + cx, y - cy) for cx, cy in CELLS[self.piece][self.r]]


@dataclass
class Placement:
    """Everything known about one locked piece."""
    index: int
    piece: str
    x: int
    y: int
    r: int
    cells: tuple
    spin: str
    lines: int
    garbage_cleared: int
    all_clear: bool
    attack: int
    surge: int
    sent: int
    garbage_added: int
    hard: bool
    frame: float
    combo: int
    b2b: int
    topped_out: bool
    # Situation when the piece appeared, before any input for it
    before: Board
    spawn_frame: float
    current: str
    held: str | None
    can_hold: bool
    preview: list[str]
    combo_before: int
    b2b_before: int
    incoming: int
    incoming_landed: int
    pieces_before: int
    gravity: float
    after: Board = None  # board after clears and garbage
    used_hold: bool = False
    inputs: list = field(default_factory=list)  # (time, "down"/"up", key)


def _js_round(v: float) -> float:
    return math.floor(v + .5)


class Engine:
    def __init__(self, options: dict | None = None, on_lock: Callable[[Placement], None] | None = None):
        o = {**LEAGUE, **(options or {})}
        o["handling"] = {**LEAGUE["handling"], **o["handling"]}
        check_options(o)
        self.o, self.h = o, o["handling"]
        self.on_lock = on_lock
        self.kicks = KICKS[o["kickset"]]
        self.board = Board()
        self.queue = Queue7Bag(o["seed"])
        self.garbage = GarbageQueue(o)
        self.network = NetworkCancel()
        self.targets: list[int] = []
        self.gravity = Ramp(o["g"], o["gincrease"], o["gmargin"])
        self.multiplier = Ramp(o["garbagemultiplier"], o["garbageincrease"], o["garbagemargin"])
        self.cap = Ramp(o["garbagecap"], o["garbagecapincrease"], o["garbagecapmargin"])
        self.frame, self.subframe = 0, 0.0
        self.held: str | None = None
        self.hold_locked = False
        self.spin: str | None = None
        self.last_was_clear = False
        self.combo = self.b2b = -1
        self.pieces = self.lines = 0
        self.stats = {k: 0 for k in ("inputs", "holds", "attack", "sent", "received", "cleared",
                                     "topcombo", "topbtb", "tspins", "allclear")}
        self.clears: dict[str, int] = {}
        self.wall = self.force_lock = self.ihs = False
        self.shift = {-1: {"held": False, "das": 0.0, "arr": 0.0}, 1: {"held": False, "das": 0.0, "arr": 0.0}}
        self.last_shift = -1
        self.soft = False
        self.keys = {"rotateCW": False, "rotateCCW": False, "rotate180": False, "hold": False}
        self.topped_out = False
        self.falling: Falling = None
        self.pending: dict = {}
        self._next_piece()
        self._snapshot()

    # ------------------------------------------------ decision bookkeeping
    def _snapshot(self) -> None:
        """Remembers the situation a new decision starts from."""
        f = self.falling
        self.pending = dict(
            before=self.board.copy(), spawn_frame=self.frame + self.subframe, current=f.piece,
            held=self.held, can_hold=not self.hold_locked and self.o["display_hold"],
            preview=self.queue.peek(self.o.get("nextcount", 5)),
            combo_before=self.combo, b2b_before=self.b2b,
            incoming=self.garbage.size, incoming_landed=self.garbage.landed(self.frame),
            pieces_before=self.pieces, gravity=self.gravity.value)
        self.used_hold = False
        self.inputs: list = []

    # ------------------------------------------------ spawning
    def _next_piece(self, hold: bool = False) -> None:
        self._spawn(self.queue.pop(), hold)

    def _spawn(self, piece: str, hold: bool) -> None:
        old = self.falling
        irs = old.irs if old else 0
        if self.h["irs"] == "hold" and old:
            irs = (self.keys["rotateCW"] - self.keys["rotateCCW"] + 2 * self.keys["rotate180"]) % 4
        if self.h["ihs"] == "hold" and self.keys["hold"] and not hold:
            self.ihs = True
        self._dcd()
        self.wall = self.force_lock = False
        if not hold:
            self.hold_locked = False
        self.falling = Falling(piece, COLS // 2 - math.ceil(WIDTHS[piece] / 2),
                               safelock=old.safelock if old else 0, irs=irs)
        if self._blocked():
            self.ihs = not self.ihs  # as in the source
            self.falling.irs = 0
        elif self.ihs:
            self.ihs = False
            self.hold()
        else:
            if self.falling.irs:
                self._rotate(self.falling.irs)
                self.falling.irs = 0
            if not self._blocked() and self._is_20g():
                while self._fall_step(1):
                    pass

    def _legal(self, x=None, y=None, r=None) -> bool:
        f = self.falling
        return self.board.legal(f.piece, f.r if r is None else r, f.x if x is None else x,
                                math.floor(f.y if y is None else y))

    def _blocked(self) -> bool:
        """True if the piece cannot spawn; after a clear it may appear higher instead."""
        if self._legal():
            return False
        if self.last_was_clear and self.o["clutch"]:
            f, y, highest = self.falling, self.falling.y, self.falling.highest
            while f.row < ROWS:
                f.y += 1
                f.highest += 1
                if self._legal():
                    return False
            f.y, f.highest = y, highest
        return True

    # ------------------------------------------------ movement
    def _should_lock(self) -> bool:
        return not self.o["infinite_movement"] and self.falling.lock_resets >= self.o["lockresets"]

    def _is_20g(self) -> bool:
        g = self.gravity.value
        natural = g > VISIBLE and bool(self.o["gravitymay20g"])
        if self.soft:
            return (self.h["sdf"] == 41 or g * self.h["sdf"] > VISIBLE) and (self.h["may20g"] or natural)
        return natural

    def _fall_step(self, amount: float) -> bool:
        f = self.falling
        y1 = _js_round(1e6 * (f.y - amount)) / 1e6
        y2 = f.y - 1
        if y1 == int(y1):
            y1 -= 1e-6
        if y2 == int(y2):
            y2 += 2e-6
        if not self._legal(y=y1) or not self._legal(y=y2):
            return False
        highest = f.highest
        if highest > y1:
            f.highest = math.floor(y1)
        f.y = y1
        self.spin = None
        if y1 < highest or self.o["infinite_movement"]:
            f.lock_resets = f.rot_resets = 0
        return True

    def _fall(self, delta: float) -> None:
        f = self.falling
        if f.safelock > 0:
            f.safelock -= 1
        fall = self.gravity.value * delta
        if self.soft:
            sdf = self.h["sdf"]
            fall = 400 * delta if sdf == 41 else max(fall * sdf, .05 * sdf)
        if self._should_lock() and not self._legal(y=f.y - 1):
            fall = 20
            self.force_lock = True
        if not self.o["infinite_movement"] and f.rot_resets > self.o["lockresets"] + 15:
            fall += .5 * delta * (f.rot_resets - (self.o["lockresets"] + 15))
        while fall > 0:
            step = min(1, fall)
            if not self._fall_step(step):
                f.locking += delta
                if f.locking > self.o["locktime"] or self.force_lock or self._should_lock():
                    if self.h["safelock"]:
                        f.safelock = 7
                    self._lock(False)
                return
            fall -= step

    def _dcd(self) -> None:
        if self.wall and self.h["dcd"]:
            for s in self.shift.values():
                s["das"] = min(s["das"], self.h["das"] - self.h["dcd"])
                s["arr"] = self.h["arr"]

    def _shift_once(self) -> None:
        f = self.falling
        if not self._legal(x=f.x + self.last_shift):
            self.wall = True
            return
        f.x += self.last_shift
        f.lock_resets = min(31, f.lock_resets + 1)
        self.wall = False
        # The source keeps a detected spin after a sideways move, though its own flags suggest
        # the game drops it. The parser tries both and lets the replay's counts decide.
        if self.o.get("shift_clears_spin"):
            self.spin = None
        if self._is_20g():
            while self._fall_step(1):
                pass
        if not self._should_lock():
            f.locking = 0

    def _auto_shift(self, delta: float) -> None:
        das, arr = self.h["das"], self.h["arr"]
        for direction, s in self.shift.items():
            if not s["held"] or self.last_shift != direction:
                continue
            extra = max(0, delta - max(0, das - s["das"]))
            s["das"] = min(s["das"] + delta, das)
            if s["das"] < das:
                continue
            s["arr"] += extra
            if s["arr"] < arr:
                continue
            times = COLS if arr == 0 else int(s["arr"] / arr)
            s["arr"] -= arr * times
            for _ in range(times):
                self._shift_once()

    def _rotate(self, amount: int) -> bool:
        f, frm = self.falling, self.falling.r
        to = (frm + amount) % 4
        x, y, dx, dy = f.x, f.y, 0, 0
        if not self._legal(r=to):
            strict = not self.o["infinite_movement"] and f.total_rotations > self.o["lockresets"] + 15
            table = self.kicks.get(f.piece + "_kicks", self.kicks["kicks"])[f"{frm}{to}"]
            for dx, dy in table:
                y = f.y - dy if strict else math.ceil(f.y) - .1 - dy
                if self._legal(f.x + dx, y, to):
                    x = f.x + dx
                    break
            else:
                return False
        f.x, f.y, f.r = x, y, to
        f.lock_resets = min(31, f.lock_resets + 1)
        f.rot_resets = min(63, f.rot_resets + 1)
        self.spin = detect_spin(self.board, f.piece, f.x, f.row, to, is_long_kick(frm, to, dx, dy),
                                self.o["spinbonuses"])
        f.total_rotations += 1
        self._dcd()
        if not self._should_lock():
            f.locking = 0
        return True

    def hold(self) -> bool:
        if self.hold_locked or not self.o["display_hold"]:
            return False
        self.stats["holds"] += 1
        self.used_hold = True
        self.hold_locked = not self.o["infinite_hold"]
        saved, self.held = self.held, self.falling.piece
        if saved:
            self._spawn(saved, True)
        else:
            self._next_piece(True)
        self.hold_locked = not self.o["infinite_hold"]
        return True

    # ------------------------------------------------ locking
    def _lock(self, hard: bool) -> Placement:
        f, spin = self.falling, self.spin or "none"
        self.hold_locked = False
        cells = f.cells()
        self.board.place(cells, PIECE_ID[f.piece])
        lines, dug = self.board.clear_lines()
        all_clear = lines > 0 and self.board.empty
        self.stats["cleared"] += dug
        difficult = spin != "none" or lines >= 4

        broken = None
        if lines:
            self.combo += 1
            clears_with_b2b = all_clear and self.o["allclears"] and self.o["allclear_b2b"]
            if clears_with_b2b:
                self.b2b += self.o["allclear_b2b"]
            elif difficult:
                self.b2b += 1
            else:
                broken, self.b2b = self.b2b, -1
        else:
            self.combo = -1
        self.stats["topcombo"] = max(self.stats["topcombo"], self.combo + 1)
        self.stats["topbtb"] = max(self.stats["topbtb"], self.b2b + 1)

        scale = self.multiplier.value
        base = clear_attack(lines, spin, max(self.b2b, 0), max(self.combo, 0), self.o["combotable"],
                            self.o["b2bchaining"])
        bonus = 1 if self.o["garbagespecialbonus"] and dug and difficult else 0
        events, surge = [], 0
        if base > 0 or bonus:
            events.append(self.garbage.round(base * scale + bonus))
        if broken is not None and self.o["b2bcharging"] and broken + 1 > self.o["b2bcharge_at"]:
            surge = math.floor((broken - self.o["b2bcharge_at"] + self.o["b2bcharge_base"] + 1) * scale)
            third = int(_js_round(surge / 3))
            events[:0] = [third, third, surge - 2 * third]
        if all_clear and self.o["allclears"]:
            events.append(self.garbage.round(self.o["allclear_garbage"] * scale))
        events = [e for e in events if e > 0]
        attack = sum(events)
        self.stats["attack"] += attack

        added = 0
        if lines:
            self.last_was_clear = True
            while events:
                left = self.garbage.cancel(events[0], self.pieces)
                if left:
                    events[0] = left
                    break
                events.pop(0)
        else:
            self.last_was_clear = False
            for column, size in self.garbage.tank(self.frame, self.cap.value, hard):
                self.board.insert_garbage(column, size)
                added += 1
        self._count(f.piece, spin, lines, all_clear)

        decision, used_hold, inputs = self.pending, self.used_hold, self.inputs
        self._next_piece()
        self.spin = None
        self.topped_out = not self._legal()
        for amount in events:
            for target in self.targets:
                self.network.send(target, amount)
        self.stats["sent"] += sum(events)
        placement = Placement(
            index=self.pieces, piece=f.piece, x=f.x, y=f.row, r=f.r, cells=tuple(sorted(cells)),
            spin=spin, lines=lines, garbage_cleared=dug, all_clear=all_clear, attack=attack, surge=surge,
            sent=sum(events), garbage_added=added, hard=hard, frame=self.frame + self.subframe,
            combo=self.combo, b2b=self.b2b, topped_out=self.topped_out, after=self.board.copy(),
            used_hold=used_hold, inputs=inputs, **decision)
        self.pieces += 1
        self.lines += lines
        self._snapshot()
        if self.on_lock:
            self.on_lock(placement)
        return placement

    def _count(self, piece: str, spin: str, lines: int, all_clear: bool) -> None:
        """Tallies clears under the names replay files use, which say "tspin" for any piece's spin."""
        if lines and all_clear:
            self.stats["allclear"] += 1
        name = ["", "single", "double", "triple", "quad"][lines]
        if spin != "none":
            self.stats["tspins"] += 1
            prefix = "minitspin" if spin == "mini" else "tspin"
            key = prefix + name + "s" if lines else ("minitspins" if spin == "mini" else "realtspins")
        elif lines:
            key = name + "s"
        else:
            return
        self.clears[key] = self.clears.get(key, 0) + 1

    # ------------------------------------------------ input
    def _advance(self, subframe: float) -> None:
        if subframe <= self.subframe:
            return
        delta = subframe - self.subframe
        self._auto_shift(delta)
        self._fall(delta)
        self.subframe = subframe

    def key_down(self, key: str, subframe: float, hoisted: bool = False) -> None:
        self._advance(subframe)
        self.stats["inputs"] += 1
        self.inputs.append((self.frame + self.subframe, "down", key))
        if key in ("moveLeft", "moveRight"):
            d = -1 if key == "moveLeft" else 1
            self.shift[d] = {"held": True, "das": self.h["das"] - self.h["dcd"] if hoisted else 0.0,
                             "arr": self.h["arr"]}
            self.last_shift = d
            self._shift_once()
        elif key == "softDrop":
            self.soft = True
        elif key == "hardDrop":
            if self.o["allow_harddrop"] and self.falling.safelock == 0:
                while self._fall_step(1):
                    pass
                self._lock(True)
        elif key == "hold":
            self.keys["hold"] = True
            self.hold()
        elif key in ("rotateCW", "rotateCCW", "rotate180"):
            self.keys[key] = True
            if key != "rotate180" or self.o["allow180"]:
                self._rotate({"rotateCW": 1, "rotateCCW": -1, "rotate180": 2}[key])

    def key_up(self, key: str, subframe: float) -> None:
        self._advance(subframe)
        self.inputs.append((self.frame + self.subframe, "up", key))
        if key in ("moveLeft", "moveRight"):
            d = -1 if key == "moveLeft" else 1
            self.shift[d]["held"] = False
            self.shift[d]["das"] = 0.0
            if self.shift[-d]["held"]:
                self.last_shift = -d
            if self.h["cancel"]:
                self.shift[-d].update(arr=self.h["arr"], das=0.0)
        elif key == "softDrop":
            self.soft = False
        elif key in self.keys:
            self.keys[key] = False

    def _interaction(self, event: dict, frame: int) -> None:
        kind, data = event.get("type"), event.get("data") or {}
        if kind == "interaction" and data.get("type") == "garbage":
            amount = data["amt"]
            if self.o["passthrough"] in ("zero", "consistent"):
                amount = self.network.receive(data["gameid"], data["ackiid"], amount)
            self.stats["received"] += amount
            self.garbage.receive(Incoming(math.inf, amount, data["size"], data["iid"], data["gameid"]))
        elif kind == "interaction_confirm" and data.get("type") == "garbage":
            self.garbage.confirm(data["iid"], data["gameid"], frame)
        elif kind == "target":
            self.targets = list(data["targets"])
        elif kind == "kev":
            victim = data["victim"]["gameid"]
            self.targets = [t for t in self.targets if t != victim]

    def tick(self, events: list[dict] = ()) -> None:
        """Advances one frame, applying replay events in order."""
        self.subframe = 0.0
        for e in events:
            if e["type"] == "keydown":
                self.key_down(e["data"]["key"], e["data"]["subframe"], bool(e["data"].get("hoisted")))
            elif e["type"] == "keyup":
                self.key_up(e["data"]["key"], e["data"]["subframe"])
            elif e["type"] == "ige":
                self._interaction(e["data"], e["frame"])
        self.frame += 1
        # The source reads the time left in the frame after bumping the counter.
        rest = 1 - self.subframe
        self._auto_shift(rest)
        self._fall(rest)
        for ramp in (self.gravity, self.multiplier, self.cap):
            ramp.tick()


# ---------------------------------------------------------------- legal placements
class Candidate(NamedTuple):
    piece: str
    x: int
    y: int
    r: int
    spin: str
    hold: bool
    cells: tuple  # sorted (column, row)
    after: tuple  # row masks after clears, bottom first
    lines: int
    garbage_cleared: int
    all_clear: bool


FULL = (1 << COLS) - 1
SHAPES = {p: [(min(c[0] for c in rot), max(c[0] for c in rot), rot) for rot in CELLS[p]] for p in PIECES}


def _positions(masks: list[int], piece: str, height: int) -> list[list[int]]:
    """legal[r][y]: bit x+2 is set if the piece fits at (x, y). x can be as low as -2."""
    out = []
    for lo, hi, rot in SHAPES[piece]:
        rows = []
        for y in range(height):
            ok = 0
            for x in range(-lo, COLS - hi):
                ok |= 1 << (x + 2)
            for cx, cy in rot:
                row = y - cy
                if row < 0:
                    ok = 0
                    break
                m = masks[row] if row < len(masks) else 0
                shifted = m << 2 >> cx if cx <= 2 else m >> (cx - 2)
                ok &= ~shifted
            rows.append(ok)
        out.append(rows)
    return out


def _move(bits: int, dx: int) -> int:
    return bits << dx if dx >= 0 else bits >> -dx


def legal_placements(board: Board, piece: str, hold: bool = False, rules: str = "all-mini+",
                     kickset: str = "SRS+") -> list[Candidate]:
    """Every distinct resting place the piece can reach from its spawn point.

    Two candidates with the same cells are kept apart only if their spin differs.
    """
    masks = board.masks
    top = max((y + 1 for y, m in enumerate(masks) if m), default=0)
    spawn_y, spawn_x = VISIBLE + 2, COLS // 2 - math.ceil(WIDTHS[piece] / 2)
    if not board.legal(piece, 0, spawn_x, spawn_y):
        return []
    # Above the stack the piece moves freely, so searching can start just over it.
    start_y = min(spawn_y, top + 4)
    height = start_y + 4
    legal = _positions(masks, piece, height)
    kicks = KICKS[kickset].get(piece + "_kicks", KICKS[kickset]["kicks"])
    seen = [[0] * height for _ in range(4)]
    slid = [[0] * height for _ in range(4)]   # reached by sliding or falling
    spun = [[0] * height for _ in range(4)]   # reached with a rotation as the last move
    long = [[0] * height for _ in range(4)]   # ...using the long T-spin kick
    todo = {(0, start_y)}
    seen[0][start_y] = slid[0][start_y] = 1 << (spawn_x + 2)
    while todo:
        r, y = todo.pop()
        bits, ok = seen[r][y], legal[r][y]
        while True:  # slide sideways as far as possible
            moved = (bits << 1 | bits >> 1) & ok
            slid[r][y] |= moved
            wider = bits | moved
            if wider == bits:
                break
            bits = wider
        seen[r][y] = bits
        if y:
            down = bits & legal[r][y - 1]
            slid[r][y - 1] |= down
            if down & ~seen[r][y - 1]:
                seen[r][y - 1] |= down
                todo.add((r, y - 1))
        for turn in (1, 3, 2):
            to = (r + turn) % 4
            left = bits
            for dx, dy in ((0, 0), *kicks[f"{r}{to}"]):
                ny = y - dy
                if not left:
                    break
                if not 0 <= ny < height:
                    continue
                hit = _move(left, dx) & legal[to][ny]
                if not hit:
                    continue
                left &= ~_move(hit, -dx)
                spun[to][ny] |= hit
                if is_long_kick(r, to, dx, dy):
                    long[to][ny] |= hit
                if hit & ~seen[to][ny]:
                    seen[to][ny] |= hit
                    todo.add((to, ny))

    found: dict[tuple, Candidate] = {}
    for r in range(4):
        for y in range(height):
            rest = seen[r][y] & ~(legal[r][y - 1] if y else 0)
            while rest:
                low = rest & -rest
                rest ^= low
                x = low.bit_length() - 3
                spins = {"none"} if slid[r][y] & low else set()
                if spun[r][y] & low:
                    spins.add(detect_spin(board, piece, x, y, r, bool(long[r][y] & low), rules))
                cells = tuple(sorted((x + cx, y - cy) for cx, cy in CELLS[piece][r]))
                for spin in spins:
                    if (cells, spin) not in found:
                        found[cells, spin] = Candidate(piece, x, y, r, spin, hold, cells,
                                                       *_result(board, cells, top))
    return list(found.values())


def _result(board: Board, cells: tuple, top: int) -> tuple:
    rows = list(board.masks[:top + 4])
    for x, y in cells:
        while y >= len(rows):
            rows.append(0)
        rows[y] |= 1 << x
    kept = [m for m in rows if m != FULL]
    lines = len(rows) - len(kept)
    dug = sum(GARBAGE in board.cells[y] for y, m in enumerate(rows) if m == FULL) if lines else 0
    while kept and not kept[-1]:
        kept.pop()
    return tuple(kept), lines, dug, lines > 0 and not kept


def all_candidates(board: Board, current: str, held: str | None, preview: list[str], can_hold: bool = True,
                   rules: str = "all-mini+", kickset: str = "SRS+") -> list[Candidate]:
    """Placements for the current piece and, if allowed, the piece that holding would bring."""
    out = legal_placements(board, current, False, rules, kickset)
    other = held or (preview[0] if preview else None)
    if can_hold and other:
        out += legal_placements(board, other, True, rules, kickset)
    return out
