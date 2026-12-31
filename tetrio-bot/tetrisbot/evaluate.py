"""Measures how closely each policy matches the player on replays it never saw."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import Dataset
from .model import Batcher, load_checkpoint, time_bin
from .policies import HeuristicPolicy, ModelPolicy, RandomPolicy
from .state_encoder import BOARD_FEATURES, FEATURE_SCALE
from .train import chosen_rows

F = {n: i for i, n in enumerate(BOARD_FEATURES)}
PIECE_NAMES = " zlosijt"
STACK = ("max_height", "holes", "bumpiness", "well_depth", "row_transitions", "t_slots")


def bootstrap(values: np.ndarray, groups: np.ndarray, n: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean with a 95% interval, resampling whole replays because moves in a game are related."""
    ids = np.unique(groups)
    sums = np.array([values[groups == g].sum() for g in ids])
    counts = np.array([(groups == g).sum() for g in ids])
    pick = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    means = sums[pick].sum(1) / counts[pick].sum(1)
    return float(values.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def divergence(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence in bits: 0 for identical distributions, 1 for disjoint ones."""
    keys = sorted(set(p) | set(q), key=str)
    a, b = (np.array([c[k] for k in keys], float) for c in (p, q))
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2
    return float(sum((x[x > 0] * np.log2(x[x > 0] / m[x > 0])).sum() for x in (a, b)) / 2)


class Scored:
    """One policy's probabilities for every candidate of the chosen examples."""

    def __init__(self, ds: Dataset, batcher: Batcher, items: np.ndarray, logp: np.ndarray):
        a = ds.a
        self.items, self.logp, self.p = items, logp, np.exp(logp)
        counts = a["offset"][items + 1] - a["offset"][items]
        self.start = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.owner = np.repeat(np.arange(len(items)), counts)
        self.rows = np.concatenate([np.arange(a["offset"][i], a["offset"][i + 1]) for i in items])
        self.true = self.start + a["target"][items]
        self.anchor, self.held, self.piece = a["c_anchor"][self.rows], a["c_hold"][self.rows], a["c_piece"][self.rows]
        self.features = batcher.c_features[self.rows] * FEATURE_SCALE
        self.top = np.array([s + np.argmax(logp[s:s + c]) for s, c in zip(self.start, counts)])
        gap = logp - logp[self.true][self.owner]
        self.better = np.add.reduceat((gap > 1e-6).astype(int), self.start)
        self.tied = np.add.reduceat((np.abs(gap) <= 1e-6).astype(int), self.start)  # includes the real move

    def within(self, k: int) -> np.ndarray:
        """Chance that the real move is among the k likeliest, ties broken at random."""
        return np.clip((k - self.better) / self.tied, 0, 1)

    def marginal(self, same: np.ndarray) -> np.ndarray:
        """Probability given to candidates that share a property with the real move."""
        return np.add.reduceat(self.p * same, self.start)

    def agree(self) -> dict[str, np.ndarray]:
        """Per example: did the most likely move match the player's, in each respect?"""
        t, m = self.true, self.top
        hold = self.marginal(self.held)
        return {
            "placement": self.within(1),
            "placement in top 3": self.within(3),
            "rotation": (self.anchor[t, 0] == self.anchor[m, 0]).astype(float),
            "column": (self.anchor[t, 2] == self.anchor[m, 2]).astype(float),
            "hold": ((hold > .5) == self.held[t]).astype(float),
            "surprise": -self.logp[t],
            "chance of the same move when sampling": self.p[t],
        }

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        noise = self.logp + rng.gumbel(size=len(self.logp))
        ends = np.append(self.start[1:], len(noise))
        return np.array([s + np.argmax(noise[s:e]) for s, e in zip(self.start, ends)])

    def moves(self, rows: np.ndarray) -> Counter:
        return Counter((PIECE_NAMES[p], int(r), int(x)) for p, (r, _, x) in zip(self.piece[rows], self.anchor[rows]))

    def stacking(self, rows: np.ndarray) -> np.ndarray:
        return self.features[rows][:, [F[n] for n in STACK]]


def situations(ds: Dataset, batcher: Batcher, items: np.ndarray) -> dict[str, np.ndarray]:
    """Groups of positions to report separately."""
    a = ds.a
    f = batcher.features[items] * FEATURE_SCALE
    height, holes = f[:, F["max_height"]], f[:, F["holes"]]
    incoming = a["context"][items, 2]
    seen = {surface(h) for h in a["board"][ds.select("train", True)]}
    new = np.array([surface(b) not in seen for b in a["board"][items]])
    return {
        "low stack (under 6)": height < 6, "middle (6 to 11)": (height >= 6) & (height < 12), "high stack (12+)": height >= 12,
        "clean board": holes == 0, "board with holes": holes > 0,
        "4+ garbage incoming": incoming >= 4, "no garbage incoming": incoming == 0,
        "surface never seen in training": new, "surface seen in training": ~new,
    }


def surface(masks: np.ndarray) -> tuple:
    """Column height differences, clipped: two boards that stack alike share a surface."""
    rows = (masks[:, None] >> np.arange(10, dtype=np.uint16)) & 1
    heights = (rows * np.arange(1, len(masks) + 1)[:, None]).max(0)
    return tuple(np.clip(np.diff(heights), -4, 4).tolist())


def policies(ds: Dataset, batcher: Batcher, run: Path) -> dict:
    out = {"random": RandomPolicy(), "heuristic": HeuristicPolicy().fit(batcher, ds, ds.select("validation", True))}
    for label, file in (("others (B)", "population"), ("direct (A)", "direct"), ("candidate (B)", "candidate")):
        if (run / f"{file}.pt").exists():
            out[label] = ModelPolicy(run / f"{file}.pt")
    return out


def evaluate(ds: Dataset, run: Path, n_boot: int = 2000, seed: int = 0) -> dict:
    batcher = Batcher(ds)
    items = ds.select("test", True)
    replay = ds.a["replay"][items]
    groups = situations(ds, batcher, items)
    rng = np.random.default_rng(seed)
    result = {"username": ds.meta["username"], "synthetic": ds.meta["synthetic"], "decisions": len(items),
              "replays": int(len(np.unique(replay))), "policies": {}}
    scored = {}
    for label, policy in policies(ds, batcher, run).items():
        s = scored[label] = Scored(ds, batcher, items, policy.log_probs(batcher, items))
        agree = s.agree()
        draws = [s.sample(rng) for _ in range(5)]
        real, spread = s.stacking(s.true), s.stacking(s.true).std(0) + 1e-6
        r = {"scores": {k: bootstrap(v, replay, n_boot) for k, v in agree.items()},
             "placement distribution distance": float(np.mean([divergence(s.moves(s.true), s.moves(d)) for d in draws])),
             "stacking distance": {n: float(np.mean([(s.stacking(d).mean(0) - real.mean(0))[i] / spread[i] for d in draws]))
                                   for i, n in enumerate(STACK)},
             "situations": {g: {"decisions": int(m.sum()), "placement": float(agree["placement"][m].mean()),
                                "surprise": float(agree["surprise"][m].mean())} for g, m in groups.items() if m.sum() >= 20}}
        if isinstance(policy, ModelPolicy):
            r["temperature"] = policy.temperature
            illegal = policy.illegal_mass(batcher, items)
            if illegal is not None:
                r["probability on impossible moves"] = illegal
        result["policies"][label] = r
    held = scored["random"].held[scored["random"].true]
    result["hold rate"] = float(held.mean())
    result["hold accuracy of always guessing the common answer"] = float(max(held.mean(), 1 - held.mean()))
    result["comparisons"] = compare(scored, replay, n_boot)
    result["on opponents' moves"] = crossover(ds, batcher, run, n_boot)
    result["timing"] = timing_report(ds, batcher, items, run, rng)
    return result


def crossover(ds: Dataset, batcher: Batcher, run: Path, n_boot: int) -> dict | None:
    """The opponents' held-out moves, predicted by both networks.

    A player model that wins here too is simply the better-trained one. Real style shows up
    as winning on the player's moves and losing on everyone else's.
    """
    items = ds.select("test", False)
    if not (run / "population.pt").exists() or not len(items):
        return None
    a, b = (-ModelPolicy(run / f"{f}.pt").log_probs(batcher, items)[chosen_rows(ds, items)] for f in ("candidate", "population"))
    mean, low, high = bootstrap(a - b, ds.a["replay"][items], n_boot)
    return {"saved": mean, "low": low, "high": high, "clear": low > 0}


def compare(scored: dict, replay: np.ndarray, n_boot: int) -> dict:
    """How much less surprising the player's moves are to one policy than another."""
    out = {}
    for a, b in (("candidate (B)", "random"), ("candidate (B)", "heuristic"), ("candidate (B)", "direct (A)"),
                 ("candidate (B)", "others (B)")):
        if a in scored and b in scored:
            gain = scored[b].agree()["surprise"] - scored[a].agree()["surprise"]
            mean, low, high = bootstrap(gain, replay, n_boot)
            out[f"{a} vs {b}"] = {"gain": mean, "low": low, "high": high, "clear": low > 0}
    return out


def timing_report(ds: Dataset, batcher: Batcher, items: np.ndarray, run: Path, rng) -> dict:
    """Predicted against real time to first key and time per piece."""
    import torch
    from .bot import sample_pace
    out = {}
    split = lambda t: np.column_stack([t[:, 0], t[:, 1] - t[:, 0]])
    real, train = split(ds.a["time"][items]), split(ds.a["time"][ds.select("train", True)])
    for label, file in (("player", "timing"), ("others", "population_timing")):
        if not (run / f"{file}.pt").exists():
            continue
        model, _ = load_checkpoint(run / f"{file}.pt")
        b = batcher.timing(items)
        with torch.no_grad():
            probs = model(b, b["first"]).softmax(2).numpy().astype(float)
        fake = np.column_stack(sample_pace(model, b, rng))
        for k, what in enumerate(("first key", "first key to lock")):
            nll = -np.log(probs[np.arange(len(items)), k, time_bin(real[:, k])] + 1e-12)
            # A fixed distribution (the player's overall pace) is the bar the model has to clear.
            usual = np.bincount(time_bin(train[:, k]), minlength=probs.shape[2]) + .5
            base = -np.log(usual / usual.sum())[time_bin(real[:, k])]
            out[f"{what}, {label} model"] = {"surprise": float(nll.mean()), "surprise of a fixed pace": float(base.mean()),
                                             **_pace(real[:, k], fake[:, k])}
        out[f"whole piece, {label} model"] = _pace(real.sum(1), fake.sum(1))
    return out


def _pace(real: np.ndarray, fake: np.ndarray) -> dict:
    return {"ks": ks(real, fake), "median real": float(np.median(real)), "median sampled": float(np.median(fake))}


def ks(a: np.ndarray, b: np.ndarray) -> float:
    """Largest gap between two cumulative distributions (0 same, 1 separate)."""
    x = np.sort(np.concatenate([a, b]))
    return float(np.abs(np.searchsorted(np.sort(a), x, "right") / len(a) - np.searchsorted(np.sort(b), x, "right") / len(b)).max())


# ---------------------------------------------------------------- whole games
def sequence_similarity(ds: Dataset, run: Path, limit: int, seed: int = 0) -> dict:
    """Replays held-out games: same seed, same garbage, but the policy picks every move.

    Shows how far a policy drifts from the player's stacking once its own choices add up.
    """
    from .bot import ImitationBot
    from .tetris_engine import Board, Queue7Bag, all_candidates
    from .policies import live_batcher
    rng = np.random.default_rng(seed)
    games = [(r, g) for r in ds.meta["replays"] if r["split"] == "test" for g in r["rounds"]
             if g["user"] == ds.meta["username"] and g["pieces"] >= 20][:limit]
    chosen = {"heuristic": HeuristicPolicy().fit(Batcher(ds), ds, ds.select("validation", True)),
              "candidate (B)": ImitationBot(run).policy}
    if (run / "population.pt").exists():
        chosen["others (B)"] = ImitationBot(run, model="population").policy
    real_pairs, real_shape = Counter(), []
    out = {name: {"pairs": Counter(), "shape": [], "same": [], "survived": []} for name in chosen}
    for _, g in games:
        real_pairs += _pairs(g["moves"])
        real_shape += g["boards"]
        garbage = {i: holes for i, holes in g["garbage"]}
        for label, policy in chosen.items():
            queue, board, held, moves = Queue7Bag(g["seed"]), Board(), None, []
            current, can_hold = queue.pop(), True
            while len(moves) < g["pieces"]:
                options = all_candidates(board, current, held, queue.peek(5), can_hold)
                if not options:
                    break
                state = {"board": board, "current": current, "held": held, "preview": queue.peek(5), "can_hold": can_hold,
                         "b2b": -1, "combo": -1, "incoming": 0, "incoming_landed": 0, "pieces_placed": len(moves),
                         "seconds": len(moves) / 2, "gravity": .02, "opponent_height": None}
                p = np.exp(policy.log_probs(live_batcher([state], [options]), np.array([0])).astype(float))
                c = options[rng.choice(len(options), p=p / p.sum())]
                if c.hold:
                    if held is None:
                        queue.pop()
                    held = current
                from .dataset import anchor
                moves.append([c.piece, *anchor(c.piece, c.r, c.cells)])
                board = Board([[1 if m >> x & 1 else 0 for x in range(10)] for m in c.after])
                for hole in garbage.get(len(moves) - 1, ()):
                    board.insert_garbage(hole, 1)
                out[label]["shape"].append([int(m) for m in board.masks[:24]])
                current = queue.pop()
            o = out[label]
            o["pairs"] += _pairs(moves)
            o["same"].append(next((i for i, (x, y) in enumerate(zip(moves, g["moves"])) if x != y), len(moves)))
            o["survived"].append(len(moves) / g["pieces"])
    return {"games": len(games), "policies": {k: {
        "column pair distance": divergence(real_pairs, o["pairs"]), "moves before first difference": float(np.mean(o["same"])),
        "share of game survived": float(np.mean(o["survived"])), "stacking": _shape_gap(real_shape, o["shape"])} for k, o in out.items()}}


def _pairs(moves: list) -> Counter:
    """Which column follows which. Finer pairs would be too rare to compare over a few games."""
    columns = [m[3] for m in moves]
    return Counter(zip(columns, columns[1:]))


def _shape_gap(real: list, fake: list) -> dict:
    from .state_encoder import board_features
    a, b = (board_features(np.array(x, np.uint16))[:, [F[n] for n in STACK]] for x in (real, fake))
    return {n: [float(a[:, i].mean()), float(b[:, i].mean())] for i, n in enumerate(STACK)}


# ---------------------------------------------------------------- report
def verdict(result: dict) -> list[str]:
    """What the numbers do and do not support, in plain words."""
    out = []
    if result["synthetic"]:
        out.append("This run used SIMULATED games. It says nothing about any real player.")
    if result["replays"] < 10:
        out.append(f"Only {result['replays']} held-out replays: treat every interval below as rough.")
    c = result["comparisons"]
    fair = c.get("candidate (B) vs heuristic")
    if fair:
        out.append("The model predicts the player better than the heuristic bot does." if fair["clear"]
                   else "The model does NOT clearly beat the heuristic bot. It has not learned the player.")
    own, cross = c.get("candidate (B) vs others (B)"), result["on opponents' moves"]
    if own is None:
        out.append("No opponent model was trained, so individual style cannot be separated from ordinary play.")
    elif own["clear"] and cross and cross["clear"]:
        out.append("It beats the same network trained on opponents on this player's moves, and loses to it on the opponents' moves. "
                   "That is evidence of tendencies specific to this player.")
    elif own["clear"]:
        out.append("It beats the same network trained on opponents, but does not clearly lose to it on the opponents' own moves. "
                   "It may just be better trained, so this is not yet evidence of individual style.")
    else:
        out.append("The model does NOT clearly beat the same network trained on opponents. "
                   "What it learned may be ordinary play rather than this player's style.")
    return out


def to_markdown(result: dict, games: dict | None = None) -> str:
    pct = lambda v: f"{100 * v[0]:.1f}% ({100 * v[1]:.1f} to {100 * v[2]:.1f})"
    p = result["policies"]
    names = list(p)
    lines = [f"# Evaluation: {result['username']}", "", *[f"- {v}" for v in verdict(result)], "",
             f"{result['decisions']} decisions from {result['replays']} replays that were not used for training. "
             "Ranges are 95% intervals from resampling whole replays.", "",
             "## Matching the player's moves", "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for key in next(iter(p.values()))["scores"]:
        cells = [f"{p[n]['scores'][key][0]:.3f}" if key == "surprise" else pct(p[n]["scores"][key]) for n in names]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append("| placement distribution distance | " + " | ".join(f"{p[n]['placement distribution distance']:.3f}" for n in names) + " |")
    lines += ["", "*Surprise* is the average negative log-probability of the real move; lower is better and it is the main score. "
              f"Hold was used {100 * result['hold rate']:.0f}% of the time, so always guessing the common answer scores "
              f"{100 * result['hold accuracy of always guessing the common answer']:.1f}% on hold.", ""]
    if "direct (A)" in p:
        lines += [f"Approach A gives {100 * p['direct (A)']['probability on impossible moves']:.1f}% of its probability to "
                  "impossible moves before they are masked out.", ""]
    lines += ["## Head to head", "", "| Comparison | Surprise saved per move | 95% interval | Clear? |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['gain']:.3f} | {v['low']:.3f} to {v['high']:.3f} | {'yes' if v['clear'] else 'no'} |"
              for k, v in result["comparisons"].items()]
    cross = result["on opponents' moves"]
    if cross:
        lines.append(f"| others (B) vs candidate (B), on opponents' moves | {cross['saved']:.3f} | "
                     f"{cross['low']:.3f} to {cross['high']:.3f} | {'yes' if cross['clear'] else 'no'} |")
    lines += ["", "## Stacking after the chosen move", "", "Difference from the player's average, in the player's standard deviations.", "",
              "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {f.replace('_', ' ')} | " + " | ".join(f"{p[n]['stacking distance'][f]:+.3f}" for n in names) + " |" for f in STACK]
    lines += ["", "## By situation", "", "Same-move rate, then surprise.", "", "| | decisions | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    for g, row in p[names[0]]["situations"].items():
        lines.append(f"| {g} | {row['decisions']} | " + " | ".join(
            f"{100 * p[n]['situations'][g]['placement']:.0f}%, {p[n]['situations'][g]['surprise']:.2f}" for n in names) + " |")
    lines += ["", "## Timing (frames, 60 per second)", "", "| | median real | median sampled | gap (KS) | surprise | surprise of a fixed pace |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {v['median real']:.1f} | {v['median sampled']:.1f} | {v['ks']:.3f} | " + (f"{v['surprise']:.3f} | {v['surprise of a fixed pace']:.3f} |" if "surprise" in v else " | |")
              for k, v in result["timing"].items()]
    if games:
        g = games["policies"]
        lines += ["", "## Whole games", "", f"{games['games']} held-out rounds replayed with the same pieces and garbage, the policy choosing every move.", "",
                  "| | " + " | ".join(g) + " |", "|---" * (len(g) + 1) + "|",
                  "| column pair distance | " + " | ".join(f"{v['column pair distance']:.3f}" for v in g.values()) + " |",
                  "| moves before first difference | " + " | ".join(f"{v['moves before first difference']:.1f}" for v in g.values()) + " |",
                  "| share of game survived | " + " | ".join(f"{100 * v['share of game survived']:.0f}%" for v in g.values()) + " |"]
        lines += [f"| {f.replace('_', ' ')} (player {next(iter(g.values()))['stacking'][f][0]:.2f}) | "
                  + " | ".join(f"{v['stacking'][f][1]:.2f}" for v in g.values()) + " |" for f in STACK]
    return "\n".join(lines) + "\n"


def write_report(result: dict, games: dict | None, run: Path) -> Path:
    (run / "evaluation.json").write_text(json.dumps({"result": result, "games": games}, indent=1))
    path = run / "evaluation.md"
    path.write_text(to_markdown(result, games))
    return path
