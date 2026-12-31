"""Simulated players that write replay-shaped files. FOR TESTS ONLY.

Nothing here is human data. These games exist to check the engine, the parser and the
training pipeline, including whether the pipeline can tell two known styles apart. Their
usernames start with "SYNTHETIC" and the dataset builder refuses them unless asked.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from .pathfinder import find_path
from .state_encoder import BOARD_FEATURES, board_features, rows_to_masks
from .tetris_engine import LEAGUE, SPIN_RANK, Engine, all_candidates

F = {n: i for i, n in enumerate(BOARD_FEATURES)}


@dataclass
class Style:
    """A linear placement preference with noise, plus a pace."""
    weights: dict = field(default_factory=lambda: {
        "mean_height": -3.0, "holes": -5.0, "bumpiness": -.7, "row_transitions": -.4, "column_transitions": -.6})
    well_column: int | None = None
    well_bonus: float = 0.0
    line_bonus: tuple = (0, -1, 0, 1, 8)
    spin_bonus: float = 3.0
    hold_bonus: float = -.3
    temperature: float = 1.0
    pace_frames: float = 14.0
    pace_spread: float = .35


def scores(style: Style, candidates: list) -> np.ndarray:
    masks = np.stack([rows_to_masks(c.after) for c in candidates])
    f = board_features(masks)
    s = sum(w * f[:, F[name]] for name, w in style.weights.items())
    s = s + np.array([style.line_bonus[c.lines] + style.spin_bonus * SPIN_RANK[c.spin] * c.lines
                      + style.hold_bonus * c.hold for c in candidates])
    if style.well_column is not None:
        others = np.delete(f[:, :10], style.well_column, 1).min(1)
        s = s + style.well_bonus * np.clip(others - f[:, style.well_column], -4, 4)
    return s / style.temperature


class Player:
    def __init__(self, gameid: int, options: dict, style: Style, rng: random.Random, other: int):
        self.gameid, self.style, self.rng, self.other = gameid, style, rng, other
        self.engine = Engine(options, on_lock=self.locked)
        self.events: list[dict] = []
        self.placements: list = []
        self.queued: list[dict] = []
        self.later: list[tuple[int, dict]] = []
        self.act_at = 20
        self.seen_iid = self.sent_iid = 0
        self.outbox: list[int] = []
        self.sent = 0

    def locked(self, p) -> None:
        self.placements.append(p)
        if p.sent:
            self.outbox.append(p.sent)

    def plan(self) -> None:
        e = self.engine
        f = e.falling
        options = all_candidates(e.board, f.piece, e.held, e.queue.peek(5), not e.hold_locked, e.o["spinbonuses"])
        if not options:
            options, choice = [], None
        else:
            s = scores(self.style, options)
            p = np.exp(s - s.max())
            choice = self.rng.choices(options, p)[0]
        keys = ["hardDrop"]
        if choice:
            # A held piece starts at the spawn point; the falling one has already dropped a little.
            start = (3 if choice.piece != "o" else 4, 22, 0) if choice.hold else (f.x, f.row, f.r)
            path = find_path(e.board, choice.piece, choice.cells, choice.spin, start, e.o["spinbonuses"])
            if path and "softDropOne" not in path:
                keys = ["hold"] * choice.hold + path
        frame, sub = e.frame, 0.0
        for key in keys:
            if sub > .7:
                frame, sub = frame + 1, 0.0
            self._press("keydown", frame, key, sub)
            self._press("keyup", frame, key, sub + .1)
            sub = round(sub + .2, 1)
        self.act_at = frame + max(2, round(self.style.pace_frames * math.exp(self.rng.gauss(0, self.style.pace_spread))))

    def _press(self, kind: str, frame: int, key: str, sub: float) -> None:
        self.queued.append({"type": kind, "frame": frame, "data": {"key": key, "subframe": round(sub, 1)}})

    def tick(self) -> None:
        e = self.engine
        now = [d for f, d in self.later if f <= e.frame]
        self.later = [(f, d) for f, d in self.later if f > e.frame]
        if e.frame >= self.act_at and not self.queued:
            self.plan()
        now += [q for q in self.queued if q["frame"] <= e.frame]
        self.queued = [q for q in self.queued if q["frame"] > e.frame]
        self.events += now
        e.tick(now)

    def ige(self, frame: int, kind: str, data: dict) -> None:
        self.later.append((frame, {"type": "ige", "frame": frame, "data": {"id": 0, "frame": frame, "type": kind, "data": data}}))


def play_round(styles, seed: int, names=("SYNTHETIC_A", "SYNTHETIC_B"), max_frames: int = 7200,
               options: dict | None = None) -> list[dict]:
    rng = random.Random(seed)
    base = {**LEAGUE, **(options or {}), "seed": rng.randrange(1, 2**31 - 2)}
    players = [Player(i + 1, base, s, random.Random(rng.random()), 2 - i) for i, s in enumerate(styles)]
    for p in players:
        p.ige(0, "target", {"targets": [p.other]})
    frame = 0
    while frame < max_frames and not any(p.engine.topped_out for p in players):
        for p in players:
            p.tick()
        frame += 1
        for a, b in (players, players[::-1]):
            for amount in a.outbox:
                a.sent_iid += 1
                data = {"type": "garbage", "gameid": a.gameid, "iid": a.sent_iid, "cid": a.sent_iid,
                        "ackiid": a.seen_iid, "amt": amount, "size": 1, "x": 0, "y": 0, "frame": frame}
                b.ige(frame + 4, "interaction", data)
                b.ige(frame + 9, "interaction_confirm", data)
                b.seen_iid = a.sent_iid
            a.outbox = []
    out = []
    for p, name in zip(players, names):
        e = p.engine
        out.append({
            "id": name.lower(), "username": name, "alive": not e.topped_out, "active": True, "naturalorder": p.gameid - 1,
            "lifetime": round(frame * 1000 / 60), "shadows": [], "shadowedBy": [None, None], "stats": {},
            "replay": {"frames": frame, "events": p.events + [{"type": "end", "frame": frame, "data": {}}],
                       "options": {**e.o, "username": name, "gameid": p.gameid, "version": 19},
                       "results": {"gameoverreason": "topout" if e.topped_out else "winner",
                                   "aggregatestats": {}, "stats": {
                           "piecesplaced": e.pieces, "lines": e.lines, "inputs": e.stats["inputs"],
                           "holds": e.stats["holds"], "clears": {**e.clears, "allclear": e.stats["allclear"]},
                           "garbage": {k: e.stats[k] for k in ("attack", "sent", "received", "cleared")}}}}})
    return out


def make_replay(styles, seed: int, rounds: int = 3, names=("SYNTHETIC_A", "SYNTHETIC_B"), **kw) -> dict:
    return {"id": f"synthetic-{seed}", "gamemode": "league", "ts": f"2026-01-{seed % 27 + 1:02d}T00:00:00.000Z",
            "version": 1, "synthetic": True,
            "users": [{"id": n.lower(), "username": n} for n in names],
            "replay": {"leaderboard": [{"id": n.lower(), "username": n} for n in names],
                       "rounds": [play_round(styles, seed * 1000 + r, names, **kw) for r in range(rounds)]}}
