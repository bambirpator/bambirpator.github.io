"""Turns boards and game situations into arrays for the models and the style report."""
from __future__ import annotations

import numpy as np

from .tetris_engine import COLS, GARBAGE, PIECES

BOARD_ROWS = 24
PIECE_INDEX = {None: 0, **{p: i + 1 for i, p in enumerate(PIECES)}}
SPIN_INDEX = {"none": 0, "mini": 1, "normal": 2}
PREVIEW = 5

BOARD_FEATURES = (
    *(f"height_{c}" for c in range(COLS)), "max_height", "mean_height", "holes", "hole_rows", "hole_depth",
    "bumpiness", "well_depth", "well_column", "deep_wells", "row_transitions", "column_transitions",
    "ready_rows", "t_slots",
)
CONTEXT = ("b2b", "combo", "incoming", "incoming_landed", "pieces_placed", "seconds", "gravity",
           "can_hold", "opponent_height", "opponent_known")
PLACEMENT_FEATURES = ("lines", "garbage_cleared", "all_clear", "spin_mini", "spin_full", "x_left", "y_low",
                      "rotation_0", "rotation_1", "rotation_2", "rotation_3", "cells_width", "cells_height")


def rows_to_masks(masks) -> np.ndarray:
    """Row bit masks, bottom first, padded or cut to BOARD_ROWS."""
    out = np.zeros(BOARD_ROWS, np.uint16)
    n = min(len(masks), BOARD_ROWS)
    out[:n] = masks[:n]
    return out


def garbage_masks(cells) -> np.ndarray:
    return np.array([sum(1 << x for x, c in enumerate(r) if c == GARBAGE) for r in cells[:BOARD_ROWS]], np.uint16)


def unpack(masks: np.ndarray) -> np.ndarray:
    """(..., rows) masks to a (..., rows, columns) boolean matrix."""
    return (masks[..., None] >> np.arange(COLS, dtype=np.uint16) & 1).astype(bool)


def board_features(masks: np.ndarray) -> np.ndarray:
    """(N, BOARD_ROWS) masks to (N, len(BOARD_FEATURES)) raw feature values."""
    g = unpack(np.atleast_2d(masks))
    n, rows, _ = g.shape
    level = np.arange(1, rows + 1)[None, :, None]
    heights = (g * level).max(1)
    under = level <= heights[:, None, :]
    holes = under & ~g
    covered = holes.sum((1, 2))
    above = np.where(holes, heights[:, None, :] - level, 0).sum((1, 2))
    walls = np.pad(heights, ((0, 0), (1, 1)), constant_values=rows)
    depth = np.minimum(walls[:, :-2], walls[:, 2:]) - heights
    well_column = depth.argmax(1)
    well_depth = np.maximum(depth.max(1), 0)
    steps = np.abs(np.diff(heights, axis=1)).astype(float)
    # The deepest well is deliberate more often than not, so bumpiness leaves it out.
    idx = np.arange(COLS - 1)[None]
    near_well = (idx == well_column[:, None]) | (idx == well_column[:, None] - 1)
    bump = np.where(near_well & (well_depth[:, None] >= 3), 0, steps).sum(1)
    padded = np.pad(g, ((0, 0), (0, 0), (1, 1)), constant_values=True)
    active = g.any(2)
    row_changes = ((padded[:, :, 1:] != padded[:, :, :-1]).sum(2) * active).sum(1)
    floor = np.pad(g, ((0, 0), (1, 0), (0, 0)), constant_values=True)
    column_changes = (floor[:, 1:] != floor[:, :-1]).sum((1, 2))
    # T-slots: an empty downward T with both lower corners filled and one overhang.
    p = np.pad(g, ((0, 0), (1, 1), (1, 1)), constant_values=True)
    p[:, -1] = False
    empty = ~p[:, 1:-1, 1:-1] & ~p[:, 1:-1, :-2] & ~p[:, 1:-1, 2:] & ~p[:, :-2, 1:-1]
    corners = p[:, :-2, :-2] & p[:, :-2, 2:]
    overhang = p[:, 2:, :-2] ^ p[:, 2:, 2:]
    open_top = ~p[:, 2:, 1:-1]
    slots = (empty & corners & overhang & open_top)[:, :, 1:-1].sum((1, 2))
    return np.column_stack([
        heights, heights.max(1), heights.mean(1), covered, holes.any(2).sum(1), above, bump, well_depth,
        well_column, (depth >= 3).sum(1), row_changes, column_changes,
        (g.sum(2) == COLS - 1).sum(1), slots,
    ]).astype(np.float32)


# Fixed scales keep inputs near 1 without depending on which replays were used.
FEATURE_SCALE = np.array([20] * COLS + [20, 20, 10, 10, 30, 20, 10, 10, 3, 60, 40, 8, 3], np.float32)
CONTEXT_SCALE = np.array([8, 6, 10, 10, 100, 120, .2, 1, 20, 1], np.float32)


def context_vector(d: dict) -> np.ndarray:
    return np.array([d["b2b"], d["combo"], d["incoming"], d["incoming_landed"], d["pieces_placed"],
                     d["seconds"], d["gravity"], d["can_hold"], d.get("opponent_height") or 0,
                     d.get("opponent_height") is not None], np.float32)


def placement_vector(c) -> np.ndarray:
    xs, ys = [x for x, _ in c.cells], [y for _, y in c.cells]
    return np.array([c.lines, c.garbage_cleared, c.all_clear, c.spin == "mini", c.spin == "normal",
                     min(xs) / 9, min(ys) / 20, *(canonical_rotation(c.piece, c.r) == r for r in range(4)),
                     (max(xs) - min(xs)) / 3, (max(ys) - min(ys)) / 3], np.float32)


def canonical_rotation(piece: str, r: int) -> int:
    """Rotations that fill identical shapes count as one: O has 1, S/Z/I have 2."""
    return 0 if piece == "o" else r % 2 if piece in "szi" else r


def piece_vector(current: str, held: str | None, preview: list[str]) -> np.ndarray:
    names = [current, held, *(preview + [None] * PREVIEW)[:PREVIEW]]
    return np.array([PIECE_INDEX[p] for p in names], np.int8)
