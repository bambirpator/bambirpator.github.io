"""Writes every verified placement from the stored replays, by all players, as JSON."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tetrisbot.config import load_config  # noqa: E402
from tetrisbot.replay_parser import parse_file  # noqa: E402

out, rounds = [], 0
for f in sorted((load_config().paths.data / "replays").glob("*.ttrm")):
    for players in parse_file(f).rounds:
        rounds += 1
        for p in players:
            for x in p.placements if p.valid else ():
                out.append({
                    "round": rounds, "user": p.username, "now": x.current, "held": x.held, "queue": x.preview,
                    "board": [[0 if not c else 2 if c == 8 else 1 for c in row] for row in x.before.cells[:26]],
                    "b2b": x.b2b_before, "combo": x.combo_before, "incoming": x.incoming, "piece": x.piece,
                    "cells": x.cells, "spin": x.spin, "lines": x.lines, "dug": x.garbage_cleared, "attack": x.attack,
                    "after": [int(m) for m in x.after.masks[:26]]})
folder = Path(sys.argv[1])
folder.mkdir(exist_ok=True)
(folder / "human.json").write_text(json.dumps(out))
print(len(out), "placements in", rounds, "rounds")
