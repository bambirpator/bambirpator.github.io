"""Finds key presses that bring a piece to a chosen placement."""
from __future__ import annotations

from collections import deque

from .tetris_engine import CELLS, KICKS, Board, detect_spin, is_long_kick

KEYS = ("moveLeft", "moveRight", "rotateCW", "rotateCCW", "rotate180")
TURNS = {"rotateCW": 1, "rotateCCW": 3, "rotate180": 2}


def _key(piece: str, x: int, y: int, r: int) -> tuple:
    return tuple(sorted((x + cx, y - cy) for cx, cy in CELLS[piece][r]))


def find_path(board: Board, piece: str, cells: tuple, spin: str, start: tuple[int, int, int],
              rules: str = "all-mini+", kickset: str = "SRS+", stepwise: bool = False) -> list[str] | None:
    """Shortest key list ending in hardDrop, or None.

    `softDrop` means dropping to the floor; with `stepwise`, "softDropOne" moves one row,
    which some tucks need.
    """
    kicks = KICKS[kickset].get(piece + "_kicks", KICKS[kickset]["kicks"])
    first = (*start, "none")
    parents: dict = {first: None}
    todo = deque([first])

    def floor(x, y, r):
        while board.legal(piece, r, x, y - 1):
            y -= 1
        return y

    while todo:
        state = todo.popleft()
        x, y, r, last = state
        low = floor(x, y, r)
        if _key(piece, x, low, r) == cells and (last if low == y else "none") == spin:
            path = ["hardDrop"]
            while parents[state]:
                state, key = parents[state]
                path.append(key)
            return path[::-1]
        moves = []
        for key in KEYS[:2]:
            nx = x + (1 if key == "moveRight" else -1)
            if board.legal(piece, r, nx, y):
                moves.append(((nx, y, r, last), key))  # the engine keeps the spin when shifting
        for key, turn in TURNS.items():
            to = (r + turn) % 4
            for dx, dy in ((0, 0), *kicks[f"{r}{to}"]):
                if board.legal(piece, to, x + dx, y - dy):
                    got = detect_spin(board, piece, x + dx, y - dy, to, is_long_kick(r, to, dx, dy), rules)
                    moves.append(((x + dx, y - dy, to, got), key))
                    break
        if low < y:
            moves.append(((x, y - 1, r, "none"), "softDropOne") if stepwise else ((x, low, r, "none"), "softDrop"))
        for new, key in moves:
            if new not in parents:
                parents[new] = (state, key)
                todo.append(new)
    return None if stepwise else find_path(board, piece, cells, spin, start, rules, kickset, True)
