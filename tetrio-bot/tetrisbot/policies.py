"""One interface for everything that can choose a placement: models and baselines."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from .dataset import Dataset, encode_candidates, situation
from .model import Batcher, combine, load_checkpoint
from .state_encoder import FEATURE_SCALE, BOARD_FEATURES, context_vector, garbage_masks, piece_vector, rows_to_masks
from .tetris_engine import Board

F = {n: i for i, n in enumerate(BOARD_FEATURES)}


class ModelPolicy:
    def __init__(self, path, temperature: float = 0.0):
        self.model, self.info = load_checkpoint(path)
        self.temperature = temperature or self.info["temperature"]

    @torch.no_grad()
    def log_probs(self, batcher: Batcher, items: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(items), 256):
            b = batcher.full(items[i:i + 256])
            out.append(combine(*self.model.candidate_scores(b), b, self.temperature).numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def illegal_mass(self, batcher: Batcher, items: np.ndarray) -> float | None:
        """Probability approach A puts on squares the piece cannot reach."""
        if self.model.kind != "direct":
            return None
        total = 0.0
        for i in range(0, len(items), 256):
            b = batcher.full(items[i:i + 256])
            hold, grid = self.model(b)
            legal = torch.zeros(grid.shape, dtype=torch.bool)
            legal[b["owner"], b["c_hold"].long(), b["c_square"]] = True
            inside = (grid.softmax(2) * legal).sum(2)
            p = torch.sigmoid(hold)
            total += (1 - inside[:, 0] * (1 - p) - inside[:, 1] * p).sum().item()
        return total / len(items)


class RandomPolicy:
    def log_probs(self, batcher: Batcher, items: np.ndarray) -> np.ndarray:
        n = batcher.a["offset"][items + 1] - batcher.a["offset"][items]
        return np.repeat(-np.log(n), n)


class HeuristicPolicy:
    """A widely used four-term evaluation (height, lines, holes, bumpiness), with noise.

    The noise level is fitted to the player's validation moves, so the comparison is with
    the best this fixed rule can do, not with a strawman that never varies.
    """

    def __init__(self, temperature: float = .3):
        self.temperature = temperature

    def scores(self, batcher: Batcher, rows: np.ndarray) -> np.ndarray:
        f = batcher.c_features[rows] * FEATURE_SCALE
        lines = batcher.a["c_placement"][rows, 0]
        return -.51 * f[:, F["mean_height"]] * 10 + .76 * lines - .36 * f[:, F["holes"]] - .18 * f[:, F["bumpiness"]]

    def log_probs(self, batcher: Batcher, items: np.ndarray, temperature: float | None = None) -> np.ndarray:
        out = []
        for i in items:
            s = self.scores(batcher, np.arange(*batcher.a["offset"][[i, i + 1]])) / (temperature or self.temperature)
            s -= s.max()
            out.append(s - np.log(np.exp(s).sum()))
        return np.concatenate(out)

    def fit(self, batcher: Batcher, ds: Dataset, items: np.ndarray) -> "HeuristicPolicy":
        from .train import chosen_rows
        rows = chosen_rows(ds, items)
        grid = [.05, .1, .2, .3, .5, .8, 1.2, 2, 4]
        self.temperature = min(grid, key=lambda t: -self.log_probs(batcher, items, t)[rows].mean())
        return self


def live_batcher(states: list[dict], candidates: list[list]) -> Batcher:
    """Wraps game situations that are not in a dataset so that policies can score them.

    Each state has board (Board), current, held, preview and the values of `situation`,
    plus pace. See bot.ImitationBot.decide.
    """
    enc = [encode_candidates(c) for c in candidates]
    a = {
        "board": np.stack([rows_to_masks(s["board"].masks) for s in states]),
        "garbage": np.stack([garbage_masks(s["board"].cells) for s in states]),
        "pieces": np.stack([piece_vector(s["current"], s["held"], s["preview"]) for s in states]),
        "context": np.stack([context_vector(s) for s in states]),
        "pace": np.array([s.get("pace") or [0, 0, 0] for s in states], np.float32),
        "offset": np.concatenate([[0], np.cumsum([len(c) for c in candidates])]),
        "target": np.zeros(len(states), int),
        **{f"c_{k}": np.concatenate([e[k] for e in enc]) for k in enc[0]},
    }

    class Wrapped(SimpleNamespace):
        def __len__(self):
            return len(states)

    return Batcher(Wrapped(a=a))


__all__ = ["ModelPolicy", "RandomPolicy", "HeuristicPolicy", "live_batcher", "situation", "Board"]
