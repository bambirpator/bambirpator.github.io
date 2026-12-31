"""The two placement models and the timing model.

Both placement models split a decision the same way:

    P(placement) = P(hold or not | state) x P(placement | state, hold choice)

* DirectModel (approach A) looks at the state only and gives every
  (rotation, row, column) square a score. It never sees what a placement leads to.
* CandidateModel (approach B) looks at the board each legal placement would leave
  and scores those boards against the state. Its hold head also sees how good the
  options with and without holding are, since that is what a hold decision weighs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from .dataset import Dataset
from .state_encoder import (BOARD_FEATURES, BOARD_ROWS, CONTEXT, CONTEXT_SCALE, FEATURE_SCALE, PIECE_INDEX,
                            PLACEMENT_FEATURES, PREVIEW, board_features, unpack)
from .tetris_engine import COLS

GRID = 4 * BOARD_ROWS * COLS
# Checkpoints carry this; raise the first number whenever a network changes shape.
LAYOUT = [2, len(BOARD_FEATURES), len(CONTEXT), len(PLACEMENT_FEATURES)]
TIME_EDGES = np.concatenate([[0], np.geomspace(1, 600, 32)])  # frames; the last bin is open-ended


def conv(a: int, b: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(4, b), nn.ReLU())


class StateNet(nn.Module):
    """Board, pieces and situation to one vector."""

    def __init__(self, channels: int, hidden: int, dropout: float):
        super().__init__()
        self.trunk = nn.Sequential(conv(2, channels), conv(channels, channels), conv(channels, channels))
        self.squeeze = nn.Sequential(nn.Conv2d(channels, 8, 1), nn.ReLU(), nn.Flatten())
        self.pieces = nn.Embedding(len(PIECE_INDEX), 12)
        size = 8 * BOARD_ROWS * COLS + 12 * (2 + PREVIEW) + len(CONTEXT) + len(BOARD_FEATURES)
        self.mix = nn.Sequential(nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.hold = nn.Linear(hidden, 1)

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        maps = self.trunk(b["board"])
        parts = [self.squeeze(maps), self.pieces(b["pieces"]).flatten(1), b["context"], b["features"]]
        return maps, self.mix(torch.cat(parts, 1))


class DirectModel(nn.Module):
    kind = "direct"

    def __init__(self, channels: int = 32, hidden: int = 192, dropout: float = .1):
        super().__init__()
        self.state = StateNet(channels, hidden, dropout)
        self.spread = nn.Linear(hidden, 32)
        self.head = nn.Sequential(nn.Conv2d(channels + 32 + 2, 64, 1), nn.ReLU(), nn.Conv2d(64, 8, 1))
        y, x = torch.meshgrid(torch.linspace(-1, 1, BOARD_ROWS), torch.linspace(-1, 1, COLS), indexing="ij")
        self.register_buffer("where", torch.stack([y, x])[None])

    def forward(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Hold logit per example, and scores [example, hold choice, rotation*row*column]."""
        maps, s = self.state(b)
        n = len(s)
        wide = self.spread(s)[:, :, None, None].expand(-1, -1, BOARD_ROWS, COLS)
        grid = self.head(torch.cat([maps, wide, self.where.expand(n, -1, -1, -1)], 1))
        return self.state.hold(s).squeeze(1), grid.reshape(n, 2, GRID)

    def candidate_scores(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        hold, grid = self(b)
        return hold, grid[b["owner"], b["c_hold"].long(), b["c_square"]]


class CandidateModel(nn.Module):
    kind = "candidate"

    def __init__(self, channels: int = 32, hidden: int = 192, dropout: float = .1):
        super().__init__()
        self.state = StateNet(channels, hidden, dropout)
        small = max(8, channels // 2 // 4 * 4)
        self.result = nn.Sequential(nn.Conv2d(2, small, 3, padding=1), nn.ReLU(), nn.Conv2d(small, small, 3, stride=(2, 1), padding=1),
                                    nn.ReLU(), nn.Conv2d(small, 4, 1), nn.ReLU(), nn.Flatten())
        size = 4 * (BOARD_ROWS // 2) * COLS + 2 * len(BOARD_FEATURES) + len(PLACEMENT_FEATURES) + 8
        self.piece = nn.Embedding(8, 8)
        self.mix = nn.Sequential(nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.weigh = nn.Parameter(torch.tensor(.5))  # how much the options themselves drive holding

    def candidate_scores(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        _, s = self.state(b)
        before = b["board"][b["owner"], :1]
        parts = [self.result(torch.cat([b["c_board"], before], 1)), b["c_features"],
                 (b["c_features"] - b["features"][b["owner"]]) * 4, b["c_placement"], self.piece(b["c_piece"])]
        scores = self.score(torch.cat([self.mix(torch.cat(parts, 1)), s[b["owner"]]], 1)).squeeze(1)
        n = len(s)
        value = group_total(scores + b.get("c_boost", 0), b["owner"] * 2 + b["c_hold"].long(), n * 2).view(n, 2)
        both = torch.isfinite(value).all(1)
        lean = torch.where(both, value[:, 1].nan_to_num(neginf=0) - value[:, 0].nan_to_num(neginf=0), 0.0)
        return self.state.hold(s).squeeze(1) + self.weigh * lean, scores


class TimingModel(nn.Module):
    """Time to the first key press, then time from there to the lock, given the chosen move.

    The second depends on the first: a long pause and a slow finish are different things.
    """
    kind = "timing"

    def __init__(self, hidden: int = 96, dropout: float = .1):
        super().__init__()
        self.pieces = nn.Embedding(len(PIECE_INDEX), 6)
        bins = len(TIME_EDGES)
        size = 6 * 3 + len(CONTEXT) + 3 + 2 * len(BOARD_FEATURES) + len(PLACEMENT_FEATURES) + 1
        self.net = nn.Sequential(nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden),
                                 nn.ReLU())
        self.first = nn.Linear(hidden, bins)
        self.rest = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(), nn.Linear(hidden, bins))

    def forward(self, b: dict, first: torch.Tensor) -> torch.Tensor:
        """Scores [example, (first key, first key to lock), bin]; `first` is the first-key time in frames."""
        h = self.net(torch.cat([self.pieces(b["pieces"][:, :3]).flatten(1), b["context"], b["pace"], b["features"],
                                   b["m_features"], b["m_placement"], b["m_hold"][:, None]], 1))
        return torch.stack([self.first(h), self.rest(torch.cat([h, torch.log1p(first)[:, None] / 6], 1))], 1)


KINDS = {m.kind: m for m in (DirectModel, CandidateModel, TimingModel)}


def time_bin(frames: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(TIME_EDGES, frames, "right") - 1, 0, len(TIME_EDGES) - 1)


# ---------------------------------------------------------------- batches
class Batcher:
    """Builds model inputs from a dataset, computing board features once."""

    def __init__(self, ds: Dataset):
        self.a = ds.a
        self.features = np.concatenate([board_features(ds.a["board"][i:i + 20000]) for i in range(0, len(ds), 20000)]) / FEATURE_SCALE
        after = ds.a["c_after"]
        self.c_features = np.concatenate([board_features(after[i:i + 20000]) for i in range(0, len(after), 20000)]) / FEATURE_SCALE

    def state(self, i: np.ndarray) -> dict:
        a = self.a
        board = np.stack([unpack(a["board"][i]), unpack(a["garbage"][i])], 1)
        return {"board": torch.from_numpy(board).float(), "pieces": torch.from_numpy(a["pieces"][i]).long(),
                "context": torch.from_numpy(a["context"][i] / CONTEXT_SCALE), "features": torch.from_numpy(self.features[i]),
                "pace": torch.from_numpy(a["pace"][i])}

    def moves(self, rows: np.ndarray, owner: np.ndarray) -> dict:
        a = self.a
        rot, row, col = a["c_anchor"][rows].astype(np.int64).T
        return {"owner": torch.from_numpy(owner), "c_board": torch.from_numpy(unpack(a["c_after"][rows])).float()[:, None],
                "c_features": torch.from_numpy(self.c_features[rows]), "c_placement": torch.from_numpy(a["c_placement"][rows]),
                "c_hold": torch.from_numpy(a["c_hold"][rows]), "c_piece": torch.from_numpy(a["c_piece"][rows]).long(),
                "c_square": torch.from_numpy((rot * BOARD_ROWS + row) * COLS + col)}

    def full(self, i: np.ndarray) -> dict:
        """Every candidate of each example, back to back."""
        start, stop = self.a["offset"][i], self.a["offset"][i + 1]
        rows = np.concatenate([np.arange(s, e) for s, e in zip(start, stop)])
        return self.state(i) | self.moves(rows, np.repeat(np.arange(len(i)), stop - start))

    def training(self, i: np.ndarray, limit: int, rng: np.random.Generator) -> dict:
        """Candidates thinned to `limit` for each hold choice, with a correction.

        `c_boost` raises the scores of sampled alternatives by log(how many each stands for),
        so thinning does not bias the learned probabilities.
        """
        a = self.a
        rows, owner, boost, label = [], [], [], []
        for n, k in enumerate(i):
            s, e = a["offset"][k], a["offset"][k + 1]
            t = s + a["target"][k]
            label.append(sum(map(len, rows)))
            rows.append([t])
            boost.append([0.0])
            for same in (True, False):
                others = np.flatnonzero((a["c_hold"][s:e] == a["c_hold"][t]) == same) + s
                others = others[others != t]
                room = limit - same
                factor = 0.0
                if len(others) > room:
                    factor = np.log(len(others) / room)
                    others = rng.choice(others, room, replace=False)
                rows.append(others)
                boost.append(np.full(len(others), factor))
            owner.append(np.full(sum(map(len, rows)) - label[-1], n))
        picks = np.concatenate(rows)
        both = np.array([len(np.unique(a["c_hold"][a["offset"][k]:a["offset"][k + 1]])) > 1 for k in i])
        state = self.state(i)
        # League replays always have an opponent. Hiding it now and then lets the bot play without one.
        state["context"][torch.from_numpy(rng.random(len(i)) < .15), -2:] = 0
        return state | self.moves(picks, np.concatenate(owner)) | {
            "c_boost": torch.from_numpy(np.concatenate(boost)).float(), "label": torch.tensor(label),
            "hold": torch.from_numpy(a["c_hold"][a["offset"][i] + a["target"][i]]).float(),
            "hold_open": torch.from_numpy(both)}

    def timing(self, i: np.ndarray) -> dict:
        rows = self.a["offset"][i] + self.a["target"][i]
        first, total = self.a["time"][i].T
        return self.state(i) | {"m_features": torch.from_numpy(self.c_features[rows]),
                                "m_placement": torch.from_numpy(self.a["c_placement"][rows]),
                                "m_hold": torch.from_numpy(self.a["c_hold"][rows]).float(),
                                "first": torch.from_numpy(first).float(),
                                "bins": torch.from_numpy(time_bin(np.column_stack([first, total - first]))).long()}


def group_total(scores: torch.Tensor, group: torch.Tensor, groups: int) -> torch.Tensor:
    """log(sum(exp(scores))) per group; minus infinity for an empty group."""
    top = torch.full((groups,), -torch.inf, dtype=scores.dtype).scatter_reduce(0, group, scores.detach(), "amax")
    total = torch.zeros(groups, dtype=scores.dtype).index_add(0, group, (scores - top[group]).exp())
    empty = total == 0
    return torch.where(empty, -torch.inf, top.masked_fill(empty, 0) + total.masked_fill(empty, 1).log())


def group_log_softmax(scores: torch.Tensor, group: torch.Tensor, groups: int) -> torch.Tensor:
    return scores - group_total(scores, group, groups)[group]


def placement_log_probs(model: nn.Module, b: dict, temperature: float = 1.0) -> torch.Tensor:
    """Log-probability of every candidate; sums to 1 over each example."""
    return combine(*model.candidate_scores(b), b, temperature)


def combine(hold: torch.Tensor, scores: torch.Tensor, b: dict, temperature: float = 1.0) -> torch.Tensor:
    n = len(hold)
    owner, held = b["owner"], b["c_hold"].long()
    inside = group_log_softmax(scores / temperature, owner * 2 + held, n * 2)
    present = torch.zeros(n * 2, dtype=torch.bool)
    present[owner * 2 + held] = True
    present = present.view(n, 2)
    gate = torch.stack([fn.logsigmoid(-hold / temperature), fn.logsigmoid(hold / temperature)], 1)
    gate = torch.log_softmax(gate.masked_fill(~present, -torch.inf), 1)
    return inside + gate[owner, held]


def placement_loss(model: nn.Module, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(placement loss, hold loss), each a mean over the batch."""
    if model.kind == "direct":  # approach A is trained over every square, legal or not
        hold, grid = model(b)
        n = torch.arange(len(hold))
        place = fn.cross_entropy(grid[n, b["hold"].long()], b["c_square"][b["label"]])
    else:
        hold, scores = model.candidate_scores(b)
        group = b["owner"] * 2 + b["c_hold"].long()
        place = -group_log_softmax(scores + b["c_boost"], group, len(hold) * 2)[b["label"]].mean()
    if b["hold_open"].any():
        gate = fn.binary_cross_entropy_with_logits(hold[b["hold_open"]], b["hold"][b["hold_open"]], reduction="sum") / len(hold)
    else:
        gate = hold.sum() * 0
    return place, gate


# ---------------------------------------------------------------- checkpoints
def save_checkpoint(path: Path, model: nn.Module, settings: dict, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": model.kind, "settings": settings, "weights": model.state_dict(), "info": info,
                "layout": LAYOUT}, path)


def load_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    if not Path(path).exists():
        raise FileNotFoundError(f"no checkpoint at {path}; run: python -m tetrisbot train")
    c = torch.load(path, weights_only=True)
    if c["layout"] != LAYOUT:
        raise ValueError(f"{path} was trained by another version of the models; train again")
    model = KINDS[c["kind"]](**c["settings"])
    model.load_state_dict(c["weights"])
    return model.eval(), c["info"]
