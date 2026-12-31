"""The playable bot. Offline only: it never connects to TETR.IO.

`ImitationBot.decide` takes any valid position and samples a move from the learned
distribution, with a learned think time. `play` runs it in the local engine by pressing
keys frame by frame, as a person's replay would.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .dataset import pace_vector
from .model import TIME_EDGES, load_checkpoint
from .pathfinder import find_path
from .policies import ModelPolicy, live_batcher
from .replay_parser import draw
from .tetris_engine import COLS, GARBAGE, PIECE_ID, PIECES, ROWS, Board, Engine, all_candidates


@dataclass
class Decision:
    piece: str
    hold: bool
    rotation: int
    column: int
    cells: tuple
    spin: str
    lines: int
    probability: float
    first_input_frames: float
    total_frames: float
    keys: list[str]
    alternatives: list[tuple[float, str]]


class ImitationBot:
    def __init__(self, run: Path, seed: int | None = None, temperature: float = 0.0, model: str = "candidate"):
        self.policy = ModelPolicy(Path(run) / f"{model}.pt", temperature)
        self.timing, _ = load_checkpoint(Path(run) / "timing.pt")
        self.info = self.policy.info
        self.rng = np.random.default_rng(seed)

    def decide(self, state: dict) -> Decision | None:
        """Chooses a move, or returns None if the piece cannot enter the board."""
        options = all_candidates(state["board"], state["current"], state["held"], state["preview"], state["can_hold"])
        if not options:
            return None
        batcher = live_batcher([state], [options])
        p = np.exp(self.policy.log_probs(batcher, np.array([0])).astype(float))
        p /= p.sum()
        n = int(self.rng.choice(len(options), p=p))
        c = options[n]
        batcher.a["target"][0] = n
        first, total = self._times(batcher)
        start = (COLS // 2 - (1 if c.piece == "o" else 2), 22, 0)
        path = find_path(state["board"], c.piece, c.cells, c.spin, start) or []
        best = sorted(range(len(options)), key=lambda i: -p[i])[:5]
        return Decision(c.piece, c.hold, c.r, min(x for x, _ in c.cells), c.cells, c.spin, c.lines, float(p[n]), first, total,
                        ["hold"] * c.hold + path, [(float(p[i]), name(options[i])) for i in best])

    @torch.no_grad()
    def _times(self, batcher) -> tuple[float, float]:
        batcher.a.setdefault("time", np.zeros((1, 2), np.float32))
        b = batcher.timing(np.array([0]))
        first, rest = (x[0] for x in sample_pace(self.timing, b, self.rng))
        return first, first + rest


@torch.no_grad()
def sample_pace(model, b: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draws the first-key time, then the time from there to the lock."""
    draw_all = lambda logits: np.array([sample_time(p, rng) for p in logits.softmax(1).numpy().astype(float)])
    first = draw_all(model(b, b["first"])[:, 0])
    return first, draw_all(model(b, torch.from_numpy(first).float())[:, 1])


def sample_time(probabilities: np.ndarray, rng: np.random.Generator) -> float:
    """Draws frames from binned probabilities, evenly within the bin."""
    k = rng.choice(len(probabilities), p=probabilities / probabilities.sum())
    top = TIME_EDGES[k + 1] if k + 1 < len(TIME_EDGES) else TIME_EDGES[k] * 1.2
    return float(rng.uniform(TIME_EDGES[k], top))


def name(c) -> str:
    return f"{'hold, ' if c.hold else ''}{c.piece.upper()} rotation {c.r} columns {min(x for x, _ in c.cells) + 1}-{max(x for x, _ in c.cells) + 1}" \
        + (f" {c.spin} spin" if c.spin != "none" else "") + (f" clears {c.lines}" if c.lines else "")


# ---------------------------------------------------------------- positions from outside
def read_state(raw: dict) -> dict:
    """Checks and converts a position given as JSON.

    {"board": ["..........", "XX.XXXXXXX"],   rows top first; '.' empty, 'G' garbage, else filled
     "current": "t", "hold": null, "queue": ["i", "o", "s", "z", "l"],
     optional: "can_hold", "b2b", "combo", "incoming", "incoming_landed", "pieces_placed",
     "seconds", "gravity", "opponent_height"}
    """
    rows = raw.get("board")
    if not isinstance(rows, list) or len(rows) > ROWS or any(not isinstance(r, str) or len(r) != COLS for r in rows):
        raise ValueError(f"board must be a list of up to {ROWS} strings of {COLS} characters")
    cells = [[0 if c in ". " else GARBAGE if c.upper() == "G" else PIECE_ID.get(c.lower(), 1) for c in r]
             for r in reversed(rows)]
    if any(all(r) for r in cells):
        raise ValueError("board has a full row, which would already have cleared")
    pieces = [raw.get("current"), *(raw.get("queue") or [])] + ([raw["hold"]] if raw.get("hold") else [])
    if any(not isinstance(p, str) or p.lower() not in PIECES or len(p) != 1 for p in pieces):
        raise ValueError(f"pieces must be one of {', '.join(PIECES)}")
    return {"board": Board(cells), "current": raw["current"].lower(), "held": raw["hold"].lower() if raw.get("hold") else None,
            "preview": [p.lower() for p in (raw.get("queue") or [])][:5], "can_hold": bool(raw.get("can_hold", True)),
            "b2b": raw.get("b2b", -1), "combo": raw.get("combo", -1), "incoming": raw.get("incoming", 0),
            "incoming_landed": raw.get("incoming_landed", 0), "pieces_placed": raw.get("pieces_placed", 0),
            "seconds": raw.get("seconds", 0), "gravity": raw.get("gravity", .02),
            "opponent_height": raw.get("opponent_height"), "pace": raw.get("pace")}


# ---------------------------------------------------------------- offline play
def play(bot: ImitationBot, seconds: float = 60, seed: int = 1, garbage_per_minute: float = 0, show=None) -> dict:
    """Plays one offline game and returns it as a replay-shaped record marked synthetic."""
    engine = Engine({"seed": seed})
    rng = np.random.default_rng(seed)
    placements: list = []
    engine.on_lock = placements.append
    events: list[dict] = []
    queued: list[dict] = []
    waiting, iid, missed = [], 0, 0
    planned = None
    while engine.frame < seconds * 60 and not engine.topped_out:
        now = [e for e in waiting if e["frame"] <= engine.frame]
        waiting = [e for e in waiting if e["frame"] > engine.frame]
        if garbage_per_minute and rng.random() < garbage_per_minute / 3600 / 2.5:
            iid += 1
            data = {"type": "garbage", "gameid": 0, "iid": iid, "cid": iid, "ackiid": 0, "amt": int(rng.integers(1, 5)), "size": 1}
            for delay, kind in ((0, "interaction"), (5, "interaction_confirm")):
                e = {"type": "ige", "frame": engine.frame + delay, "data": {"type": kind, "data": data}}
                (waiting if delay else now).append(e)
        if planned != engine.pieces:
            planned = engine.pieces
            if placements and show:
                show(placements[-1], engine)
            queued, ok = _schedule(bot, engine, placements)
            missed += not ok
        now += [e for e in queued if e["frame"] <= engine.frame]
        queued = [e for e in queued if e["frame"] > engine.frame]
        events += now
        engine.tick(now)
    minutes = engine.frame / 3600
    return {"synthetic": True, "bot": bot.info["username"], "pieces": engine.pieces, "lines": engine.lines,
            "topped_out": engine.topped_out, "seconds": engine.frame / 60, "pieces_per_second": engine.pieces / (engine.frame / 60),
            "attack_per_minute": engine.stats["attack"] / minutes, "clears": engine.clears, "plans_missed": missed,
            "board": engine.board, "placements": placements,
            "replay": {"frames": engine.frame, "events": events, "options": engine.o}}


def _schedule(bot: ImitationBot, e: Engine, placements: list) -> tuple[list[dict], bool]:
    """Key events for the next piece, spread over the time the timing model asks for."""
    d = e.pending
    state = {"board": e.board, "current": e.falling.piece, "held": e.held, "preview": e.queue.peek(5),
             "can_hold": not e.hold_locked, "b2b": e.b2b, "combo": e.combo, "incoming": d["incoming"],
             "incoming_landed": d["incoming_landed"], "pieces_placed": e.pieces, "seconds": e.frame / 60,
             "gravity": e.gravity.value, "opponent_height": None,
             "pace": pace_vector([p.frame - p.spawn_frame for p in placements[-8:]])}
    choice = bot.decide(state)
    keys = choice.keys if choice and choice.keys and "softDropOne" not in choice.keys else ["hardDrop"]
    ok = choice is not None and keys == choice.keys
    # Presses are spread evenly between the first key and the lock, in tenths of a frame.
    first, total = (choice.first_input_frames, choice.total_frames) if choice else (0, 0)
    start = max(e.frame, d["spawn_frame"] + first)
    gap = max(.2, (total - first) / max(1, len(keys) - 1))
    out = []
    for i, key in enumerate(keys):
        tenth = round((start + i * gap) * 10)
        for kind, at in (("keydown", tenth), ("keyup", tenth + 1)):
            out.append({"type": kind, "frame": at // 10, "data": {"key": key, "subframe": at % 10 / 10}})
    return out, ok


def save_game(game: dict, path: Path) -> None:
    keep = {k: v for k, v in game.items() if k not in ("board", "placements")}
    Path(path).write_text(json.dumps(keep))


def print_step(p, engine) -> None:
    print(f"\n#{p.index + 1} {p.piece.upper()}{' (held)' if p.used_hold else ''} after {p.frame - p.spawn_frame:.0f} frames"
          + (f", clears {p.lines}" if p.lines else ""))
    print(draw(engine.board))
