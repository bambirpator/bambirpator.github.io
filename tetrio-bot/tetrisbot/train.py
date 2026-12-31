"""Trains the placement and timing models, with logs, loss graphs and checkpoints."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as fn

from .dataset import Dataset
from .model import KINDS, Batcher, combine, placement_loss, save_checkpoint


def _batches(items: np.ndarray, size: int, rng: np.random.Generator | None = None):
    items = rng.permutation(items) if rng is not None else items
    for i in range(0, len(items), size):
        yield items[i:i + size]


def chosen_rows(ds: Dataset, items: np.ndarray) -> np.ndarray:
    """Where each example's real move sits when all its candidates are laid end to end."""
    counts = ds.a["offset"][items + 1] - ds.a["offset"][items]
    return np.concatenate([[0], np.cumsum(counts)[:-1]]) + ds.a["target"][items]


@torch.no_grad()
def placement_nll(model, batcher: Batcher, ds: Dataset, items: np.ndarray, temperatures=(1.0,)) -> list[float]:
    """Average surprise at the player's real choices, per temperature; lower is better."""
    model.eval()
    totals = np.zeros(len(temperatures))
    for part in _batches(items, 256):
        b = batcher.full(part)
        hold, scores = model.candidate_scores(b)
        rows = torch.from_numpy(chosen_rows(ds, part))
        totals -= [combine(hold, scores, b, t)[rows].sum().item() for t in temperatures]
    return (totals / len(items)).tolist()


@torch.no_grad()
def timing_nll(model, batcher: Batcher, items: np.ndarray) -> float:
    model.eval()
    b = batcher.timing(items)
    return fn.cross_entropy(model(b, b["first"]).flatten(0, 1), b["bins"].flatten()).item()


def calibrate(model, batcher: Batcher, ds: Dataset, items: np.ndarray) -> float:
    """Picks the sampling temperature that best explains validation choices."""
    grid = [.6, .7, .8, .9, 1.0, 1.1, 1.25, 1.4, 1.7]
    return grid[int(np.argmin(placement_nll(model, batcher, ds, items, grid)))]


def train_model(kind: str, ds: Dataset, batcher: Batcher, settings: dict, t, out: Path, target: bool = True,
                start_from=None, log=print) -> dict:
    """Trains one model on the chosen player (target=True) or on their opponents."""
    torch.manual_seed(t.seed)
    rng = np.random.default_rng(t.seed)
    model = KINDS[kind](**settings)
    if start_from is not None:
        model.load_state_dict(start_from.state_dict())
    train, val = ds.select("train", target), ds.select("validation", target)
    if not len(train) or not len(val):
        raise ValueError(f"no {'player' if target else 'opponent'} examples to train on")
    optimiser = torch.optim.AdamW(model.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
    history, best, best_weights, waited, began = [], np.inf, None, 0, time.time()
    for epoch in range(1, t.epochs + 1):
        model.train()
        losses, holds, seen = 0.0, 0.0, 0
        for part in _batches(train, t.batch_size, rng):
            if kind == "timing":
                b = batcher.timing(part)
                loss, hold = fn.cross_entropy(model(b, b["first"]).flatten(0, 1), b["bins"].flatten()), torch.zeros(())
            else:
                loss, hold = placement_loss(model, batcher.training(part, t.max_candidates, rng))
            optimiser.zero_grad()
            (loss + hold).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            losses, holds, seen = losses + loss.item() * len(part), holds + hold.item() * len(part), seen + len(part)
        score = timing_nll(model, batcher, val) if kind == "timing" else placement_nll(model, batcher, ds, val)[0]
        history.append({"epoch": epoch, "train_loss": losses / seen, "train_hold_loss": holds / seen,
                        "validation_nll": score, "seconds": round(time.time() - began, 1)})
        log(f"  {out.stem} epoch {epoch}: train {losses / seen:.3f} + hold {holds / seen:.3f}, validation {score:.3f}")
        if score < best - 1e-3:
            best, waited, best_weights = score, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= t.patience:
                break
    model.load_state_dict(best_weights)
    info = {"validation_nll": best, "epochs": len(history), "examples": len(train), "username": ds.meta["username"],
            "trained_on": "player" if target else "opponents", "synthetic": ds.meta["synthetic"], "temperature": 1.0}
    if kind != "timing":
        info["temperature"] = calibrate(model, batcher, ds, val)
    save_checkpoint(out, model, settings, info)
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, history[0])
        w.writeheader()
        w.writerows(history)
    _plot(history, out)
    return info


def _plot(history: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
    ax.plot(x, [h["train_loss"] + h["train_hold_loss"] for h in history], label="Training loss")
    ax.plot(x, [h["validation_nll"] for h in history], label="Validation surprise (all placements)")
    ax.set(xlabel="Epoch", title=out.stem.replace("_", " "))
    ax.set_xticks(x if len(x) < 16 else x[::max(1, len(x) // 10)])
    ax.grid(alpha=.3)
    ax.legend()
    fig.savefig(out.with_suffix(".png"), dpi=130)
    plt.close(fig)


def train_all(ds: Dataset, cfg, out: Path, log=print, only: set | None = None) -> dict:
    """Both approaches on the player, approach B on their opponents, and timing for each."""
    batcher = Batcher(ds)
    size = {"channels": cfg.model.channels, "hidden": cfg.model.hidden, "dropout": cfg.model.dropout}
    small = {"dropout": cfg.model.dropout}
    has_others = len(ds.select("train", False)) and len(ds.select("validation", False))
    results = {}
    for name, kind, settings, target in (("direct", "direct", size, True), ("candidate", "candidate", size, True),
                                         ("timing", "timing", small, True), ("population", "candidate", size, False),
                                         ("population_timing", "timing", small, False)):
        if (not target and not has_others) or (only and name not in only):
            continue
        results[name] = train_model(kind, ds, batcher, settings, cfg.train, out / f"{name}.pt", target, log=log)
    (out / "training.json").write_text(json.dumps(results, indent=1))
    return results
