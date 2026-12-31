"""Turns verified replays into training examples, split by whole replay.

One example is one placed piece. The input is the situation when the piece appeared, and
the target is where it went, whether hold was used, and how long it took. Every legal
placement is stored too, so models can be compared on the same set of choices.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .replay_parser import describe, parse_file
from .state_encoder import (BOARD_ROWS, canonical_rotation, context_vector, garbage_masks, piece_vector,
                            placement_vector, rows_to_masks)
from .tetris_engine import GARBAGE, all_candidates

SPLITS = ("train", "validation", "test")
VERSION = 2


class DatasetError(RuntimeError):
    pass


def split_replays(ids: list[str], validation: float, test: float, seed: int) -> dict[str, str]:
    """Assigns whole replays to splits, stable as long as the set of replays is."""
    order = sorted(set(ids), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())
    if len(order) < 3:
        raise DatasetError(f"need at least 3 usable replays to make train, validation and test sets, found {len(order)}")
    n_test, n_val = max(1, round(len(order) * test)), max(1, round(len(order) * validation))
    names = ["test"] * n_test + ["validation"] * n_val
    return {i: names[k] if k < len(names) else "train" for k, i in enumerate(order)}


def anchor(piece: str, r: int, cells: tuple) -> tuple[int, int, int]:
    """(rotation, lowest row, leftmost column); identifies the filled cells uniquely."""
    return canonical_rotation(piece, r), min(min(y for _, y in cells), BOARD_ROWS - 1), min(x for x, _ in cells)


def situation(p, opponent_height: int | None) -> dict:
    return {"b2b": p.b2b_before, "combo": p.combo_before, "incoming": p.incoming,
            "incoming_landed": p.incoming_landed, "pieces_placed": p.pieces_before,
            "seconds": p.spawn_frame / 60, "gravity": p.gravity, "can_hold": p.can_hold,
            "opponent_height": opponent_height}


def pace_vector(durations: list[float]) -> list[float]:
    """Recent time per piece in seconds: last, one before, mean of the last eight."""
    recent = [d / 60 for d in durations[-8:]]
    return [recent[-1] if recent else 0, recent[-2] if len(recent) > 1 else 0,
            sum(recent) / len(recent) if recent else 0]


def encode_candidates(candidates: list) -> dict:
    return {
        "after": np.stack([rows_to_masks(c.after) for c in candidates]),
        "placement": np.stack([placement_vector(c) for c in candidates]),
        "hold": np.array([c.hold for c in candidates]),
        "piece": np.array([" zlosijt".index(c.piece) for c in candidates], np.int8),
        "anchor": np.array([anchor(c.piece, c.r, c.cells) for c in candidates], np.int8),
    }


def _examples(args) -> tuple[list[dict], dict]:
    path, username, allow_synthetic = args
    parsed = parse_file(path)
    if parsed.synthetic and not allow_synthetic:
        raise DatasetError(f"{path} is a simulated game")
    info = {"replay": parsed.replay_id, "ts": parsed.ts, "synthetic": parsed.synthetic, "report": describe(parsed),
            "players": len(parsed.players), "verified": sum(p.valid for p in parsed.players), "unmatched": 0,
            "blockout": 0, "rounds": []}
    out = []
    for round_players in parsed.rounds:
        for player in round_players:
            if not player.valid:
                continue
            rivals = [p for p in round_players if p is not player and p.valid]
            durations: list[float] = []
            o = player.options
            for p in player.placements:
                duration = p.frame - p.spawn_frame
                options = all_candidates(p.before, p.current, p.held, p.preview, p.can_hold,
                                         o.get("spinbonuses", "all-mini+"), o.get("kickset", "SRS+"))
                same = [i for i, c in enumerate(options) if c.cells == p.cells and c.hold == p.used_hold]
                exact = [i for i in same if options[i].spin == p.spin]
                if not same:
                    # A piece that spawned above its normal row (a clutch) has no candidates.
                    info["unmatched" if options else "blockout"] += 1
                else:
                    first = next((t for t, kind, _ in p.inputs if kind == "down"), p.frame) - p.spawn_frame
                    out.append({
                        "board": rows_to_masks(p.before.masks), "garbage": garbage_masks(p.before.cells),
                        "pieces": piece_vector(p.current, p.held, p.preview),
                        "context": context_vector(situation(p, rivals[0].height_at(p.spawn_frame) if rivals else None)),
                        "pace": np.array(pace_vector(durations), np.float32),
                        "target": (exact or same)[0], "time": np.array([first, duration], np.float32),
                        "is_target": player.username == username, "round": player.round_index,
                        "index": p.index, "user": player.username, **{f"c_{k}": v for k, v in encode_candidates(options).items()}})
                durations.append(duration)
            info["rounds"].append({
                "user": player.username, "round": player.round_index, "seed": o.get("seed"), "won": player.won,
                "pieces": len(player.placements), "totals": player.totals,
                # Rows of garbage received after each piece, so a model can replay the same game.
                "garbage": [[p.index, [row.index(0) for row in p.after.cells[:p.garbage_added] if 0 in row and GARBAGE in row]]
                            for p in player.placements if p.garbage_added],
                "moves": [[p.piece, *anchor(p.piece, p.r, p.cells)] for p in player.placements],
                "boards": [rows_to_masks(p.after.masks).tolist() for p in player.placements]})
    return out, info


@dataclass
class Dataset:
    a: dict[str, np.ndarray]
    meta: dict

    def __len__(self) -> int:
        return len(self.a["target"])

    def select(self, split: str, target: bool | None = True) -> np.ndarray:
        """Example numbers in a split; target=True for the chosen player, False for opponents."""
        keep = self.a["split"] == SPLITS.index(split)
        if target is not None:
            keep &= self.a["is_target"] == target
        return np.flatnonzero(keep)

    def candidates(self, i: int) -> slice:
        return slice(self.a["offset"][i], self.a["offset"][i + 1])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "dataset.npz", **self.a)
        (folder / "dataset.json").write_text(json.dumps(self.meta))

    @classmethod
    def load(cls, folder: Path) -> "Dataset":
        if not (folder / "dataset.npz").exists():
            raise DatasetError(f"no dataset in {folder}; run: python -m tetrisbot dataset")
        meta = json.loads((folder / "dataset.json").read_text())
        if meta["version"] != VERSION:
            raise DatasetError("dataset was built by another version; rebuild it")
        with np.load(folder / "dataset.npz") as z:
            return cls({k: z[k] for k in z.files}, meta)


def build(files: list[Path], username: str, validation: float, test: float, seed: int,
          min_coverage: float = .99, allow_synthetic: bool = False, workers: int | None = None,
          split_up: bool = True) -> Dataset:
    """With split_up=False everything is kept together, for describing play but not for training."""
    if not files:
        raise DatasetError(f"no replay files containing {username}; see: python -m tetrisbot collect")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_examples, [(f, username, allow_synthetic) for f in files]))
    infos = [info for _, info in results]
    usable = [(ex, info) for ex, info in results if any(e["is_target"] for e in ex)]
    if not usable:
        raise DatasetError("no replay passed verification:\n" + "\n".join(i["report"] for i in infos))
    ids = [info["replay"] for _, info in usable]
    if len(set(ids)) != len(ids):
        raise DatasetError("the same replay appears twice")
    split = split_replays(ids, validation, test, seed) if split_up else {i: "train" for i in ids}
    rows, replay_of = [], []
    for n, (examples, _) in enumerate(usable):
        rows += examples
        replay_of += [n] * len(examples)
    a = {k: np.stack([r[k] for r in rows]) for k in ("board", "garbage", "pieces", "context", "pace", "time")}
    a |= {k: np.array([r[k] for r in rows]) for k in ("target", "is_target", "round", "index")}
    a |= {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k.startswith("c_")}
    users = sorted({r["user"] for r in rows})
    a["user"] = np.array([users.index(r["user"]) for r in rows])
    a["offset"] = np.concatenate([[0], np.cumsum([len(r["c_hold"]) for r in rows])])
    a["replay"] = np.array(replay_of)
    a["split"] = np.array([SPLITS.index(split[ids[n]]) for n in replay_of], np.int8)
    for _, info in usable:
        info["split"] = split[info["replay"]]
    ds = Dataset(a, {"version": VERSION, "username": username, "users": users, "split_up": split_up, "synthetic": any(i["synthetic"] for i in infos),
                     "replays": [i for _, i in usable], "rejected": [i for i in infos if i not in [u for _, u in usable]]})
    ds.meta["validation"] = validate(ds, min_coverage)
    return ds


def validate(ds: Dataset, min_coverage: float) -> dict:
    """Checks the finished dataset; raises on anything that would make training misleading."""
    a, problems = ds.a, []
    counts = np.diff(a["offset"])
    if (a["target"] >= counts).any() or (counts < 1).any():
        problems.append("a target lies outside its candidate list")
    by_split = [set(a["replay"][a["split"] == s]) for s in range(3)]
    if by_split[0] & by_split[1] or by_split[0] & by_split[2] or by_split[1] & by_split[2]:
        problems.append("a replay is in more than one split")
    for name, s in zip(SPLITS, range(3)):
        if ds.meta["split_up"] and not (a["is_target"] & (a["split"] == s)).any():
            problems.append(f"the {name} split has no examples from {ds.meta['username']}")
    for key in ("context", "pace", "time", "c_placement"):
        if not np.isfinite(a[key]).all():
            problems.append(f"{key} has missing values")
    if (a["time"] < 0).any() or (a["time"][:, 0] > a["time"][:, 1] + 1e-3).any():
        problems.append("a piece has a negative duration")
    unmatched = sum(r["unmatched"] for r in ds.meta["replays"])
    coverage = len(ds) / max(1, len(ds) + unmatched)
    if coverage < min_coverage:
        problems.append(f"only {coverage:.1%} of real placements are in the generated list (need {min_coverage:.0%})")
    # Each chosen candidate must give the board the replay reached (before garbage arrives).
    chosen = a["offset"][:-1] + a["target"]
    same_round = (a["replay"][1:] == a["replay"][:-1]) & (a["round"][1:] == a["round"][:-1]) \
        & (a["is_target"][1:] == a["is_target"][:-1]) & (a["index"][1:] == a["index"][:-1] + 1)
    no_garbage = (a["garbage"][1:] != 0).sum(1) <= (a["garbage"][:-1] != 0).sum(1)
    i = np.flatnonzero(same_round & no_garbage)
    wrong = (a["c_after"][chosen[i]] != a["board"][i + 1]).any(1)
    if len(i) and wrong.mean() > .001:
        problems.append(f"{wrong.mean():.2%} of chosen placements do not lead to the next recorded board")
    if problems:
        raise DatasetError("dataset check failed: " + "; ".join(problems))
    return {"examples": len(ds), "coverage": coverage, "boards_compared": int(len(i)),
            **{f"{n}_{who}": int(len(ds.select(n, t))) for n in SPLITS for who, t in (("target", True), ("others", False))},
            "replays": {n: sum(r["split"] == n for r in ds.meta["replays"]) for n in SPLITS},
            "rejected_replays": len(ds.meta["rejected"])}
