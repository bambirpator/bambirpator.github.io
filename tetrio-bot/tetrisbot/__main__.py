"""Command line: python -m tetrisbot <command>. Run without arguments for the list."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m tetrisbot")
    ap.add_argument("--config", help="config file (default: config.toml)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("collect", help="list the player's recent league replays from the public API")
    sub.add_parser("import", help="check and store .ttrm files placed in data/inbox")
    p = sub.add_parser("inspect", help="rebuild one replay and show its boards")
    p.add_argument("file")
    p.add_argument("--boards", type=int, default=5, help="placements to draw per player")
    sub.add_parser("dataset", help="verify replays and build the training set")
    p = sub.add_parser("train", help="train all models")
    p.add_argument("--epochs", type=int)
    p = sub.add_parser("evaluate", help="score the models on held-out replays")
    p.add_argument("--no-games", action="store_true", help="skip the whole-game comparison")
    sub.add_parser("style", help="describe the player and every opponent, from the stored replays")
    p = sub.add_parser("suggest", help="choose a move for a position given as JSON")
    p.add_argument("state")
    p.add_argument("--seed", type=int)
    p = sub.add_parser("play", help="play an offline game")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--garbage", type=float, default=0, help="garbage rows per minute")
    p.add_argument("--show", action="store_true", help="draw the board after every piece")
    p.add_argument("--save", help="write the game's inputs to a JSON file")
    args = ap.parse_args()
    cfg = load_config(args.config)
    try:
        return COMMANDS[args.command](args, cfg) or 0
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _manifest(cfg):
    from .replay_collector import Manifest
    return Manifest(cfg.paths.data, cfg.player.username)


def _dataset(cfg):
    from .dataset import Dataset, DatasetError
    ds = Dataset.load(cfg.paths.data)
    if ds.meta["username"] != cfg.player.username:
        raise DatasetError(f"the dataset is for {ds.meta['username']}, but the config says {cfg.player.username}; rebuild it")
    return ds


def _run(cfg) -> Path:
    return cfg.paths.runs / cfg.player.username


def _bot(args, cfg):
    from .bot import ImitationBot
    bot = ImitationBot(_run(cfg), args.seed, cfg.bot.temperature)
    if bot.info["synthetic"]:
        print("note: this model was trained on simulated games, not on a real player")
    return bot


def collect(args, cfg):
    from .api_client import ChannelClient
    from .replay_collector import WHY_MANUAL
    from .replay_collector import collect as run
    m = _manifest(cfg)
    client = ChannelClient(cfg.api.base, cfg.api.seconds_between_requests)
    n = run(client, m, cfg.api.page_size, cfg.api.max_pages)
    print(f"{cfg.player.username}: {n['listed']} records, {n['new']} new, {n['pruned']} pruned, {n['available']} still viewable")
    print(WHY_MANUAL.format(inbox=m.inbox))
    todo = sorted((e for e in m.entries.values() if e.get("link") and not e["pruned"] and not e.get("file")), key=lambda e: e["ts"], reverse=True)
    for e in todo:
        print(f"  {e['ts'][:16]}  {e['link']}  {' vs '.join(e['players'])}")


def import_(args, cfg):
    from .replay_collector import import_inbox
    m = _manifest(cfg)
    results = import_inbox(m, cfg.dataset.allow_synthetic)
    for name, ok, note in results:
        print(f"{'imported' if ok else 'skipped '}  {name}: {note}")
    print(f"{len(m.files())} replays of {cfg.player.username} stored" if results else f"no files in {m.inbox}")


def inspect(args, cfg):
    from .replay_parser import describe, draw, parse_file
    r = parse_file(args.file)
    print(describe(r))
    for p in r.rounds[0]:
        for x in p.placements[:args.boards]:
            print(f"\n{p.username} #{x.index + 1}: {x.piece.upper()} rotation {x.r}{', from hold' if x.used_hold else ''}, "
                  f"cleared {x.lines}, {x.frame - x.spawn_frame:.0f} frames\n{draw(x.after)}")
    return 0 if all(p.valid for p in r.players) else 1


def dataset(args, cfg):
    from .dataset import build
    d = cfg.dataset
    ds = build(_manifest(cfg).files(), cfg.player.username, d.validation_fraction, d.test_fraction, d.split_seed,
               d.min_label_coverage, d.allow_synthetic)
    ds.save(cfg.paths.data)
    for r in ds.meta["replays"] + ds.meta["rejected"]:
        print(r["report"])
    print(json.dumps(ds.meta["validation"], indent=1))


def train(args, cfg):
    from .train import train_all
    if args.epochs:
        cfg.train.epochs = args.epochs
    train_all(_dataset(cfg), cfg, _run(cfg))
    print(f"saved to {_run(cfg)}")


def evaluate(args, cfg):
    from .evaluate import evaluate as run
    from .evaluate import sequence_similarity, write_report
    ds = _dataset(cfg)
    result = run(ds, _run(cfg), cfg.evaluate.bootstrap)
    games = None if args.no_games else sequence_similarity(ds, _run(cfg), cfg.evaluate.rollouts)
    path = write_report(result, games, _run(cfg))
    print(path.read_text())


def style(args, cfg):
    from .dataset import build
    from .style import write_report
    d = cfg.dataset
    ds = build(_manifest(cfg).files(), cfg.player.username, 0, 0, 0, d.min_label_coverage, d.allow_synthetic, split_up=False)
    print(write_report(ds, _run(cfg) / "style.md", cfg.evaluate.bootstrap).read_text())


def suggest(args, cfg):
    from .bot import read_state
    d = _bot(args, cfg).decide(read_state(json.loads(Path(args.state).read_text())))
    if d is None:
        print("no legal move: the piece cannot enter the board")
        return 1
    print(f"{'hold, then ' if d.hold else ''}{d.piece.upper()} rotation {d.rotation}, leftmost column {d.column + 1}, clears {d.lines}")
    print(f"probability {d.probability:.2f}, first key after {d.first_input_frames:.0f} frames, locks after {d.total_frames:.0f}")
    print("keys:", " ".join(d.keys))
    print("most likely moves:")
    for p, text in d.alternatives:
        print(f"  {p:.2f}  {text}")


def play(args, cfg):
    from .bot import play as run
    from .bot import print_step, save_game
    from .replay_parser import draw
    g = run(_bot(args, cfg), args.seconds, args.seed, args.garbage, print_step if args.show else None)
    print(draw(g["board"]))
    print(f"{g['pieces']} pieces in {g['seconds']:.0f} s ({g['pieces_per_second']:.2f}/s), {g['lines']} lines, "
          f"{g['attack_per_minute']:.0f} attack/min{', topped out' if g['topped_out'] else ''}")
    if args.save:
        save_game(g, Path(args.save))


COMMANDS = {"collect": collect, "import": import_, "inspect": inspect, "dataset": dataset, "train": train,
            "evaluate": evaluate, "style": style, "suggest": suggest, "play": play}

if __name__ == "__main__":
    sys.exit(main())
