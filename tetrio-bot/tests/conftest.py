import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def oracle_dir():
    """Where @haelp/teto is installed: TETO_DIR, or the project folder."""
    for d in filter(None, (os.environ.get("TETO_DIR"), ROOT)):
        if (Path(d) / "node_modules/@haelp/teto").exists() and shutil.which("node"):
            return str(d)


def run_oracle(rounds):
    where = oracle_dir()
    if not where:
        pytest.skip("reference engine not installed (npm install @haelp/teto@4.2.9)")
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp, "in.json"), Path(tmp, "out.json")
        src.write_text(json.dumps(rounds))
        done = subprocess.run(["node", str(ROOT / "tools/oracle.mjs"), str(src), str(out)], text=True,
                              capture_output=True, env={**os.environ, "TETO_DIR": where})
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(out.read_text())


def random_round(seed, frames=1500):
    """Random key mashing and garbage under random handling and rules. Not gameplay data."""
    from tetrisbot.tetris_engine import LEAGUE
    rnd = random.Random(seed)
    das = rnd.choice([1, 5, 6.7, 8, 10, 12.5])
    o = {**LEAGUE, "seed": rnd.randrange(1, 2**31 - 2),
         "g": rnd.choice([.02, .02, .3, 2, 25]), "messiness_change": rnd.choice([1, 1, .3]),
         "messiness_inner": rnd.choice([0, 0, .2]), "messiness_nosame": rnd.random() < .5,
         "garbageincrease": rnd.choice([.008, .3]), "garbagemargin": rnd.choice([200, 10800]),
         "openerphase": rnd.choice([0, 14]), "b2bchaining": rnd.random() < .2,
         "roundmode": rnd.choice(["down", "down", "rng"]), "gmargin": rnd.choice([100, 7200]),
         "messiness_timeout": rnd.choice([0, 0, 500]),
         "spinbonuses": rnd.choice(["all-mini+", "all-mini+", "T-spins", "all", "all+", "all-mini", "T-spins+", "mini-only", "none"]),
         "kickset": rnd.choice(["SRS+", "SRS+", "SRS", "SRS-X"]),
         "handling": {"arr": rnd.choice([0, 0, 1, 1.7, 3]), "das": das, "dcd": rnd.choice([0, 0, 1]),
                      "sdf": rnd.choice([6, 20, 41]), "safelock": rnd.random() < .5, "cancel": rnd.random() < .3,
                      "may20g": rnd.random() < .7, "irs": rnd.choice(["off", "hold", "tap"]),
                      "ihs": rnd.choice(["off", "hold", "tap"])}}
    events, held, iid, waiting = [{"type": "ige", "frame": 0, "data": {"type": "target", "data": {"targets": [2]}}}], set(), 0, []
    keys = ["moveLeft"] * 4 + ["moveRight"] * 4 + ["rotateCW", "rotateCCW", "rotate180", "softDrop", "hardDrop", "hold"]
    for f in range(1, frames):
        if rnd.random() < .012:
            iid += 1
            events.append({"type": "ige", "frame": f, "data": {"type": "interaction", "data": {
                "type": "garbage", "gameid": 2, "iid": iid, "ackiid": max(0, iid - 3), "amt": rnd.randint(1, 5), "size": 1}}})
            waiting.append((f + rnd.randint(0, 25), iid))
        for when, w in [w for w in waiting if w[0] <= f]:
            waiting.remove((when, w))
            events.append({"type": "ige", "frame": f, "data": {"type": "interaction_confirm", "data": {
                "type": "garbage", "gameid": 2, "iid": w, "ackiid": 0, "amt": 1, "size": 1}}})
        sub = 0
        while rnd.random() < .3 and sub < .9:
            sub = round(rnd.uniform(sub, .9), 1)
            if held and rnd.random() < .6:
                k = rnd.choice(sorted(held))
                held.discard(k)
                events.append({"type": "keyup", "frame": f, "data": {"key": k, "subframe": sub}})
            else:
                k = rnd.choice(keys)
                held.add(k)
                events.append({"type": "keydown", "frame": f, "data": {"key": k, "subframe": sub, "hoisted": rnd.random() < .05}})
    return {"options": o, "gameid": 1, "opponents": [2], "events": events, "frames": frames}
