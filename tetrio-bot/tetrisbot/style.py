"""Describes the player's habits and separates them from what their opponents also do.

Three layers, from least to most specific:
  general strategy   what any sensible player does: the heuristic already predicts it
  shared patterns    what the opponents in the same games do too
  individual         where the player differs from those opponents beyond chance
Only the third layer is this player's style.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import Dataset
from .evaluate import F, bootstrap
from .model import Batcher
from .state_encoder import FEATURE_SCALE


def habits(ds: Dataset, batcher: Batcher, items: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Habit name to (value per decision, whether that decision counts)."""
    a = ds.a
    rows = a["offset"][items] + a["target"][items]
    before, after = batcher.features[items] * FEATURE_SCALE, batcher.c_features[rows] * FEATURE_SCALE
    c, move = a["context"][items], a["c_placement"][rows]
    lines, spin = move[:, 0], move[:, 3] + move[:, 4] > 0
    piece = a["c_piece"][rows]
    every = np.ones(len(items), bool)
    height, holes = before[:, F["max_height"]], before[:, F["holes"]]
    new_holes = np.maximum(after[:, F["holes"]] - holes, 0)
    deep, col = after[:, F["well_depth"]] >= 3, after[:, F["well_column"]]
    clears = lines > 0
    pressed = c[:, 2] >= 4
    # What was possible, so that choices are compared only where there was a choice.
    start, stop = a["offset"][items], a["offset"][items + 1]
    could_clear = np.maximum.reduceat(a["c_placement"][:, 0], a["offset"][:-1])[items] > 0
    could_spin = np.maximum.reduceat(((a["c_placement"][:, 3] + a["c_placement"][:, 4]) > 0) & (a["c_placement"][:, 0] > 0),
                                     a["offset"][:-1])[items]
    clean = np.minimum.reduceat(batcher.c_features[:, F["holes"]] * FEATURE_SCALE[F["holes"]], a["offset"][:-1])[items] <= holes
    del start, stop
    seconds = a["time"][items, 1] / 60
    return {
        "Stacking: well on the right (9-0 style)": (col == 9, deep),
        "Stacking: well on the left": (col == 0, deep),
        "Stacking: well inside, columns 3-4 or 7-8 (6-3 style)": (np.isin(col, (2, 3, 6, 7)), deep),
        "Stacking: well elsewhere (columns 2, 5, 6 or 9)": (np.isin(col, (1, 4, 5, 8)), deep),
        "Stacking: well depth": (after[:, F["well_depth"]], deep),
        "Stacking: surface roughness": (after[:, F["bumpiness"]], every),
        "Holes: makes one when avoidable": (new_holes > 0, clean),
        "Holes: average on the board": (holes, every),
        "Holes: clears a line when the board has holes": (clears, (holes > 0) & could_clear),
        "Clears: takes a line when one is available": (clears, could_clear),
        "Clears: share that are four lines": (lines == 4, clears),
        "Clears: share that are single lines without a spin": ((lines == 1) & ~spin, clears),
        "Spins: takes a line-clearing spin when available": (spin & clears, could_spin),
        "Spins: T pieces used for a spin": (spin, piece == 7),
        "Spins: T-slots kept on the board": (after[:, F["t_slots"]], every),
        "Combo: continues when possible": (clears, could_clear & (c[:, 1] >= 0)),
        "Back-to-back: average chain": (np.maximum(c[:, 0], 0), every),
        "Hold: uses it": (a["c_hold"][rows], c[:, 7] > 0),
        "Hold: uses it with garbage coming": (a["c_hold"][rows], (c[:, 7] > 0) & pressed),
        "Risk: average stack height": (height, every),
        "Risk: skips a clear on a high stack": (~clears, could_clear & (height >= 12)),
        "Pressure: clears with 4+ garbage coming": (clears, could_clear & pressed),
        "Pace: seconds per piece": (seconds, every),
        "Pace: seconds per piece with garbage coming": (seconds, pressed),
        "Pace: seconds per piece on a high stack": (seconds, height >= 12),
    }


def units(ds: Dataset) -> tuple[np.ndarray, str]:
    """What to resample: whole replays, or single rounds while there are too few replays."""
    if len(ds.meta["replays"]) >= 10:
        return ds.a["replay"], "replays"
    return ds.a["replay"] * 100 + ds.a["round"], "rounds"


def analyse(ds: Dataset, n_boot: int = 2000, min_count: int = 40) -> list[dict]:
    """Compares the player with all opponents together, and gives each opponent's own figure.

    The interval is on the difference within the same games and is widened for the number of
    habits tested (Bonferroni), so chance finds are rare.
    """
    batcher = Batcher(ds)
    mine, theirs = np.flatnonzero(ds.a["is_target"]), np.flatnonzero(~ds.a["is_target"])
    a, b = habits(ds, batcher, mine), habits(ds, batcher, theirs) if len(theirs) else None
    _, group = np.unique(units(ds)[0], return_inverse=True)
    n = group.max() + 1
    pick = np.random.default_rng(0).integers(0, n, (n_boot * 5, n))
    level, out = .05 / len(a), []
    for name, (value, counts) in a.items():
        if counts.sum() < min_count:
            continue
        mean, low, high = bootstrap(value[counts].astype(float), group[mine][counts], n_boot)
        row = {"habit": name, "player": mean, "low": low, "high": high, "decisions": int(counts.sum()), "others": None,
               "individual": None, "each": {}}
        if b and b[name][1].sum() >= min_count:
            sums = []
            for (v, k), items in ((a[name], mine), (b[name], theirs)):
                g = group[items][k]
                sums += [np.bincount(g, v[k].astype(float), n), np.bincount(g, minlength=n)]
            with np.errstate(invalid="ignore", divide="ignore"):
                gap = sums[0][pick].sum(1) / sums[1][pick].sum(1) - sums[2][pick].sum(1) / sums[3][pick].sum(1)
            lo, hi = np.nanquantile(gap, [level / 2, 1 - level / 2])
            row.update(others=float(sums[2].sum() / sums[3].sum()), gap_low=float(lo), gap_high=float(hi), individual=bool(lo > 0 or hi < 0))
            v, k = b[name]
            for u in np.unique(ds.a["user"][theirs]):
                some = k & (ds.a["user"][theirs] == u)
                if some.sum() >= 15:
                    row["each"][ds.meta["users"][u]] = float(v[some].mean())
        out.append(row)
    return out


def scoreboard(ds: Dataset) -> list[dict]:
    """Totals per player, from the numbers the game recorded."""
    out: dict[str, dict] = {}
    for replay in ds.meta["replays"]:
        for g in replay["rounds"]:
            s, r = g["totals"]["stats"], g["totals"]["rates"]
            if not r:
                continue
            p = out.setdefault(g["user"], {"rounds": 0, "won": 0, "seconds": 0.0, "sums": {}})
            p["rounds"] += 1
            p["won"] += g["won"]
            seconds = s["piecesplaced"] / r["pps"] if r.get("pps") else 0
            p["seconds"] += seconds
            c, gb = s["clears"], s["garbage"]
            for k, v in {"pieces": s["piecesplaced"], "lines": s["lines"], "attack": gb["attack"], "sent": gb["sent"],
                         "cleared": gb["cleared"], "keys": s["inputs"], "faults": s["finesse"]["faults"], "quads": c["quads"],
                         "tsd": c["tspindoubles"], "tst": c["tspintriples"], "tss": c["tspinsingles"], "all_clear": c["allclear"],
                         "vs": r.get("vsscore", 0) * seconds}.items():
                p["sums"][k] = p["sums"].get(k, 0) + v
    rows = []
    for user, p in out.items():
        s, minutes = p["sums"], p["seconds"] / 60
        rows.append({"player": user, "rounds won": f"{p['won']} of {p['rounds']}", "pieces": s["pieces"],
                     "pieces per second": f"{s['pieces'] / p['seconds']:.2f}", "attack per minute": f"{s['attack'] / minutes:.1f}",
                     "VS score": f"{s['vs'] / p['seconds']:.0f}", "attack per piece": f"{s['attack'] / s['pieces']:.2f}",
                     "attack per line": f"{s['attack'] / max(1, s['lines']):.2f}",
                     "attack spent blocking garbage": f"{100 * (1 - s['sent'] / max(1, s['attack'])):.0f}%",
                     "garbage rows cleared per 100 pieces": f"{100 * s['cleared'] / s['pieces']:.0f}",
                     "keys per piece": f"{s['keys'] / s['pieces']:.2f}", "finesse faults per 100 pieces": f"{100 * s['faults'] / s['pieces']:.0f}",
                     "quads per 100 pieces": f"{100 * s['quads'] / s['pieces']:.1f}",
                     "full T-spin clears per 100 pieces": f"{100 * (s['tss'] + s['tsd'] + s['tst']) / s['pieces']:.1f}",
                     "all clears": s["all_clear"]})
    return sorted(rows, key=lambda r: (r["player"] != ds.meta["username"], -r["pieces"]))


def to_markdown(rows: list[dict], ds: Dataset) -> str:
    me, n = ds.meta["username"], len(ds.meta["replays"])
    unit = units(ds)[1]
    lines = [f"# How {me} and their opponents play", ""]
    if ds.meta["synthetic"]:
        lines += ["**Simulated games. This says nothing about any real player.**", ""]
    board = scoreboard(ds)
    if board:
        shown = board[:8]
        lines += [f"## Results over {n} replays", "", "| | " + " | ".join(r["player"] for r in shown) + " |", "|---" * (len(shown) + 1) + "|"]
        lines += [f"| {k} | " + " | ".join(str(r[k]) for r in shown) + " |" for k in board[0] if k != "player"] + [""]
    lines += [f"## Habits", "", f"Each habit is compared between {me} and the opponents in the same games. A difference counts as clear only if it "
              f"holds up when whole {unit} are resampled, allowing for the number of habits tested.", ""]
    if n < 20:
        lines += [f"With {n} replays, a clear difference may only be a difference from these particular opponents, and a missing one "
                  "is not proof of similarity.", ""]
    names = list(dict.fromkeys(u for r in rows for u in r["each"]))
    names = names if len(names) <= 6 else []  # beyond that only the pooled figure is readable
    heads = names or ["Opponents"]
    for title, keep in (("Clear differences", True), ("No clear difference", False), ("Could not be compared", None)):
        some = [r for r in rows if r["individual"] is keep]
        if not some:
            continue
        lines += [f"### {title}", "", f"| Habit | {me} (95% interval) | " + " | ".join(heads) + " | Decisions |", "|---" * (len(heads) + 3) + "|"]
        for r in some:
            cells = [r["each"].get(u) for u in names] or [r["others"]]
            lines.append(f"| {r['habit']} | {r['player']:.3g} ({r['low']:.3g} to {r['high']:.3g}) | "
                         + " | ".join("" if c is None else format(c, ".3g") for c in cells) + f" | {r['decisions']} |")
        lines.append("")
    lines += ["Shares run from 0 to 1. Opponents met in ranked games are of similar rank, so they show what is common at this level, "
              "not among all players."]
    return "\n".join(lines) + "\n"


def write_report(ds: Dataset, path: Path, n_boot: int = 2000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(analyse(ds, n_boot), ds))
    return path
