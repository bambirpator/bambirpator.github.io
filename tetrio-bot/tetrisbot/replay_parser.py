"""Reads .ttrm files and rebuilds every placement by re-running the recorded inputs.

A .ttrm is JSON. The parts used here (names from the typings in @haelp/teto 4.2.9):

    ts, id, gamemode, users[]
    replay.rounds[round][player].id / .username / .alive
        .replay.frames                 length in 1/60 s frames
        .replay.options                rules, seed and the player's handling settings
        .replay.events[]               {frame, type: keydown|keyup|ige|full|end|..., data}
        .replay.results.stats          what the game itself counted

Boards are not stored, so they have to be simulated. `results.stats` is then the check that
the simulation is right: a wrong hole column or a missed input quickly changes the piece,
line and clear counts.
"""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

from .tetris_engine import PIECE_ID, VISIBLE, Engine, Placement, UnsupportedOptions

# Garbage rules changed at this moment; the engine only implements the newer ones.
NEW_GARBAGE_SINCE = "2025-05-06T19:00:00"
CLEAR_KEYS = ("singles", "doubles", "triples", "quads", "tspinsingles", "tspindoubles", "tspintriples",
              "minitspinsingles", "minitspindoubles", "minitspintriples", "allclear")


class ReplayFormatError(ValueError):
    """The file is not laid out as documented above."""


@dataclass
class Check:
    name: str
    recorded: object
    rebuilt: object
    required: bool

    @property
    def ok(self) -> bool:
        return self.recorded == self.rebuilt


@dataclass
class ParsedPlayer:
    replay_id: str
    round_index: int
    username: str
    user_id: str
    won: bool
    frames: int
    options: dict
    placements: list[Placement]
    checks: list[Check]
    error: str | None = None
    height_frames: list[int] = field(default_factory=list)
    heights: list[int] = field(default_factory=list)
    totals: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """True only if every required check was present in the file and matched."""
        required = [c for c in self.checks if c.required]
        return self.error is None and bool(required) and all(c.ok for c in required)

    def height_at(self, frame: float) -> int:
        """Stack height at a moment, for use as the opponent's situation."""
        i = bisect_right(self.height_frames, frame) - 1
        return self.heights[i] if i >= 0 else 0


@dataclass
class ParsedReplay:
    replay_id: str
    ts: str
    gamemode: str | None
    synthetic: bool
    rounds: list[list[ParsedPlayer]]

    @property
    def players(self) -> list[ParsedPlayer]:
        return [p for r in self.rounds for p in r]


def _need(obj, key: str, where: str):
    if not isinstance(obj, dict) or key not in obj:
        have = sorted(obj)[:12] if isinstance(obj, dict) else type(obj).__name__
        raise ReplayFormatError(f"expected '{key}' in {where}, found {have}")
    return obj[key]


def load(path: str | Path) -> dict:
    try:
        raw = json.loads(Path(path).read_text("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ReplayFormatError(f"{path} is not JSON: {e}") from e
    check_layout(raw)
    return raw


def check_layout(raw: dict) -> None:
    if isinstance(raw, dict) and isinstance(raw.get("data"), list):
        raise ReplayFormatError("this is the older .ttrm layout (top-level 'data' list), which is not supported")
    rounds = _need(_need(raw, "replay", "file"), "rounds", "replay")
    if not isinstance(rounds, list) or not rounds:
        raise ReplayFormatError("replay.rounds is empty")
    for i, players in enumerate(rounds):
        for p in players:
            where = f"round {i}"
            r = _need(p, "replay", where)
            for key in ("frames", "events", "options"):
                _need(r, key, f"{where} replay")


def parse_file(path: str | Path) -> ParsedReplay:
    return parse(load(path), Path(path).stem)


def parse(raw: dict, fallback_id: str = "unknown") -> ParsedReplay:
    check_layout(raw)
    replay_id, ts = str(raw.get("id") or fallback_id), str(raw.get("ts") or "")
    names = {u.get("id"): u.get("username") for u in raw.get("users") or []}
    rounds = []
    for i, players in enumerate(raw["replay"]["rounds"]):
        rounds.append([_parse_player(p, replay_id, i, ts, names) for p in players])
    return ParsedReplay(replay_id, ts, raw.get("gamemode"), bool(raw.get("synthetic")), rounds)


def _parse_player(p: dict, replay_id: str, index: int, ts: str, names: dict) -> ParsedPlayer:
    r = p["replay"]
    options = {k: v for k, v in r["options"].items() if v is not None}
    username = p.get("username") or names.get(p.get("id")) or options.get("username") or "?"
    out = ParsedPlayer(replay_id, index, username.lower(), str(p.get("id")), bool(p.get("alive")),
                       int(r["frames"]), options, [], [])
    if ts and ts[:19] < NEW_GARBAGE_SINCE:
        out.error = f"recorded {ts[:10]}, before the garbage rules this engine implements"
        return out
    results = r.get("results") or {}
    stats = results.get("stats") or {}
    out.totals = {"stats": stats, "rates": results.get("aggregatestats") or {}, "ending": results.get("gameoverreason")}
    try:
        best = None
        for shift_clears_spin in (False, True):  # see Engine._shift_once
            placements: list[Placement] = []
            engine, checks = simulate(r["events"], {**options, "shift_clears_spin": shift_clears_spin},
                                      out.frames, placements)
            checks += _stat_checks(engine, stats)
            score = (all(c.ok for c in checks if c.required), sum(c.ok for c in checks))
            if best is None or score > best[0]:
                best = score, placements, checks
                out.options["shift_clears_spin"] = shift_clears_spin
            if all(c.ok for c in checks):
                break
        _, out.placements, out.checks = best
    except UnsupportedOptions as e:
        out.error = str(e)
        return out
    except (KeyError, TypeError) as e:
        out.error = f"unexpected event layout: {type(e).__name__} {e}"
        return out
    for pl in out.placements:
        out.height_frames.append(int(pl.frame))
        out.heights.append(max((y + 1 for y, m in enumerate(pl.after.masks) if m), default=0))
    if not any(c.required for c in out.checks):
        out.error = "file has no results.stats, so the rebuild cannot be verified"
    return out


def simulate(events: list[dict], options: dict, frames: int, placements: list | None = None):
    """Runs one player's events. Returns the engine and any snapshot comparisons."""
    placements = [] if placements is None else placements
    engine = Engine(options, on_lock=placements.append)
    checks, i = [], 0
    # Events keep the order they were written in; frames never go backwards.
    # The end frame is played too: a losing player's last piece locks on it.
    while engine.frame <= frames and not engine.topped_out:
        now = []
        while i < len(events) and events[i]["frame"] <= engine.frame:
            now.append(events[i])
            if events[i]["type"] == "full":
                checks += _snapshot_checks(engine, events[i])
            i += 1
        engine.tick(now)
    return engine, checks


def _snapshot_checks(engine: Engine, event: dict) -> list[Check]:
    """'full' events carry a board and queue; compare them when they are filled in."""
    game = (event.get("data") or {}).get("game") or {}
    out = []
    board = game.get("board")
    if board and any(any(row) for row in board):
        ours = [[bool(c) for c in row] for row in engine.board.cells]
        theirs = [[bool(c) for c in row] for row in board]
        # The typings note that stored boards are top row first.
        out.append(Check(f"board at frame {event['frame']}", True, theirs[::-1] == ours[:len(theirs)], True))
    bag = [str(b).lower() for b in game.get("bag") or []]
    if bag and all(b in PIECE_ID for b in bag):
        mine = [engine.falling.piece, *engine.queue.peek(len(bag))]
        out.append(Check(f"queue at frame {event['frame']}", True, bag in (mine[:len(bag)], mine[1:]), True))
    return out


def _stat_checks(engine: Engine, stats: dict) -> list[Check]:
    if not stats:
        return []
    out = []

    def add(name, recorded, rebuilt, required):
        if recorded is not None:
            out.append(Check(name, recorded, rebuilt, required))

    garbage, clears = stats.get("garbage") or {}, stats.get("clears") or {}
    add("pieces", stats.get("piecesplaced"), engine.pieces, True)
    add("lines", stats.get("lines"), engine.lines, True)
    add("holds", stats.get("holds"), engine.stats["holds"], True)
    add("garbage cleared", garbage.get("cleared"), engine.stats["cleared"], True)
    mine = {**engine.clears, "allclear": engine.stats["allclear"]}
    for key in CLEAR_KEYS:
        add(key, clears.get(key), mine.get(key, 0), True)
    for key in ("tspins", "topbtb", "topcombo"):
        add(key, stats.get(key), engine.stats[key], True)
    add("garbage attack", garbage.get("attack"), engine.stats["attack"], True)
    # Reported but not required: the game counts these a little differently.
    add("inputs", stats.get("inputs"), engine.stats["inputs"], False)
    for key in ("sent", "received"):
        add(f"garbage {key}", garbage.get(key), engine.stats[key], False)
    return out


def draw(board, height: int = VISIBLE) -> str:
    """Text picture of a board."""
    names = {v: k.upper() for k, v in PIECE_ID.items()} | {0: "·", 8: "▒"}
    top = min(height, max((y + 1 for y, m in enumerate(board.masks) if m), default=1))
    return "\n".join("|" + "".join(names[c] for c in board.cells[y]) + "|" for y in reversed(range(top)))


def describe(parsed: ParsedReplay) -> str:
    lines = [f"{parsed.replay_id}  {parsed.ts}  {'SYNTHETIC ' if parsed.synthetic else ''}rounds: {len(parsed.rounds)}"]
    for p in parsed.players:
        state = "verified" if p.valid else f"REJECTED ({p.error or 'does not match recorded stats'})"
        lines.append(f"  round {p.round_index + 1} {p.username:<18} {len(p.placements):>4} placements  {state}")
        lines += [f"      {c.name}: file says {c.recorded}, rebuilt {c.rebuilt}{'' if c.required else ' (not required)'}"
                  for c in p.checks if not c.ok]
    return "\n".join(lines)
